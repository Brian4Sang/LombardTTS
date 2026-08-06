#!/bin/bash
# 多语种数据管道:TOS → 本地滚动 staging → B 机解压。6 worker,shard 级断点续传。
# 选量(按实测 小时/shard):EN≈3000h = librispeech 全30 + tedlium 全部 + gigaspeech 每3取1×64;
#                        JA≈3000h = laboro 每3取1×67 + reazon 每35取1×35。
set -u
export PATH=$HOME:$PATH
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
STAGE=/data2/niushihao/multiling_staging
JDIR=/data2/niushihao/multiling_jsonl
B="ssh -p <PORT> root@<TRAIN_HOST>"  # 内部训练机,按各自环境填写   # 08-04 B 机挂,落地端切 A(目标同为 /efs 共享盘)
BROOT=/efs/train/brianiu/qwen3gemma/multiling
TOS=tos://asr-opensource/normalized
mkdir -p $STAGE $JDIR

list_shards() {  # list_shards <ds/lang>  → 排序后的 shards_XXXX 名单
  ~/tosutil ls $TOS/$1/ 2>/dev/null | grep -oE "shards_[0-9]+\.tar" | sed 's/\.tar//' | sort -u
}

QUEUE=$STAGE/queue.txt
if [ ! -f $QUEUE ]; then
  : > $QUEUE
  list_shards librispeech/en-us      | awk '{print "librispeech|en-us|"$0"|q"}' >> $QUEUE
  list_shards tedlium_v2/en-us       | awk '{print "tedlium_v2|en-us|"$0"|n"}' >> $QUEUE
  list_shards gigaspeech/en-us       | awk 'NR%3==1' | head -64 | awk '{print "gigaspeech|en-us|"$0"|n"}' >> $QUEUE
  list_shards laboro_tv_speech/ja-jp | awk 'NR%3==1' | head -67 | awk '{print "laboro_tv_speech|ja-jp|"$0"|n"}' >> $QUEUE
  list_shards reazonspeech_v2/ja-jp  | awk 'NR%35==1' | head -35 | awk '{print "reazonspeech_v2|ja-jp|"$0"|n"}' >> $QUEUE
  echo "queue built: $(wc -l < $QUEUE) shards"
fi
$B "mkdir -p $BROOT/{librispeech,tedlium_v2,gigaspeech,laboro_tv_speech,reazonspeech_v2}"

worker() {
  local wid=$1
  while true; do
    local line
    line=$(flock $QUEUE.lock -c "head -1 $QUEUE.todo 2>/dev/null; sed -i 1d $QUEUE.todo 2>/dev/null") || true
    [ -z "$line" ] && break
    local ds lang shard hasq
    IFS='|' read -r ds lang shard hasq <<< "$line"
    [ -f "$JDIR/$ds/.done_$shard" ] && continue
    mkdir -p $JDIR/$ds
    local ok=1
    # 1) jsonl(留本地做清单)
    ~/tosutil cp $TOS/$ds/$lang/$shard.itn.jsonl $JDIR/$ds/$shard.itn.jsonl >/dev/null 2>&1 || ok=0
    [ "$hasq" = "q" ] && { ~/tosutil cp $TOS/$ds/$lang/$shard.ASR.qwen3asr.json $JDIR/$ds/$shard.ASR.qwen3asr.json >/dev/null 2>&1 || ok=0; }
    # 2) tar → 流式发 B 解压(重试2次)
    local try
    for try in 1 2 3; do
      ~/tosutil cp $TOS/$ds/$lang/$shard.tar $STAGE/w$wid.tar >/dev/null 2>&1 || { ok=0; continue; }
      if cat $STAGE/w$wid.tar | $B "tar xf - -C $BROOT/$ds"; then ok=1; break; else ok=0; sleep $((try*10)); fi
    done
    rm -f $STAGE/w$wid.tar
    if [ $ok -eq 1 ]; then
      touch $JDIR/$ds/.done_$shard
      echo "$(date +%H:%M:%S) W$wid done $ds/$shard"
    else
      echo "$(date +%H:%M:%S) W$wid FAIL $ds/$shard" | tee -a $STAGE/fail.log
    fi
  done
}

# 每轮把未完成的重建为 todo(自然支持失败重跑)
PASS=0
while true; do
  PASS=$((PASS+1))
  : > $QUEUE.todo
  while IFS='|' read -r ds lang shard hasq; do
    [ -f "$JDIR/$ds/.done_$shard" ] || echo "$ds|$lang|$shard|$hasq" >> $QUEUE.todo
  done < $QUEUE
  NREM=$(wc -l < $QUEUE.todo)
  echo "$(date '+%F %T') PASS$PASS 剩余 $NREM"
  [ "$NREM" -eq 0 ] && break
  [ "$PASS" -gt 4 ] && { echo "4轮仍有失败,退出"; exit 1; }
  for w in 1 2 3 4 5 6; do worker $w & done
  wait
done
echo SHIP_ALL_DONE
