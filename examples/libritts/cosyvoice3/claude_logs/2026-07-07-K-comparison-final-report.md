# K-prefix 对比终版报告:K=1 vs K=4 vs K=8(2026-07-07)

> 评测协议:`tools/eval_lombard_suite.py`,A(instruction dev)/B(read)各 100 条
> 固定文本 × (none + 5 噪音类型 × 3 dB) × 4 音色(1021/1166 dev + b1/b10 read 独有),
> 每模型 12800 条合成;Direction/Mono 按同集同类型真实 Δ 符号判;CER=whisper large-v3
> (中文归一);SIM=campplus 余弦;Δ_real 与合成侧逐文本配对。
> 明细见 `eval_out/lombard_suite/{adapter_ep99,k4_ep98,k8_ep78}/report.md`。

## 1. 三模型总表

| | K=1 (adapter ep99) | K=4 (ep98) | K=8 (ep78) |
|---|---|---|---|
| 可训参数 | 0.69M Linear | 2.23M MLP | 4.06M MLP |
| token best CV | 2.9686 / .270 | 2.9399 / .272 | **2.9332 / .274** |
| A: Δratio rms / centroid / hf | .37 / .24 / .93 | .36 / **.32** / .89 | −.01 / .07 / .39 |
| A: Δratio dur | −.23(反向) | **.93** | −1.28 |
| B: Δratio rms / centroid / hf | .47 / .59 / .72 | **.54 / .90 / .97** | .21 / .29 / .43 |
| B: Δratio f0_mean | .84 | .75 | .24 |
| A: Direction rms / hf | .65 / .71 | **.67 / .74** | .48 / .61 |
| B: Direction rms / hf | .67 / .67 | **.71 / .73** | .57 / .61 |
| CER(条件合成, A/B) | .011 / .050 | .012 / .051 | .011 / .040 |
| SIM(条件合成) | .777 / .784 | .783 / .783 | .772 / .780 |

## 2. 核心结论

1. **K=4 当选主模型**(计划 §11.7 规则:K=4 明显优于 K=1、K=8 无增量收益——实际
   K=8 是显著倒退)。K=4 相对 K=1:方向命中率全面小幅领先;幅度上 B 集大幅改善
   (centroid .59→.90、hf .72→.97),**duration 从方向错误(−.23)修到 .93**,
   即多 token 拿到了 K=1 缺失的时长/韵律线索——支持"单 token 信息瓶颈"假设
   (计划结论方向 A)。
2. **token CV loss 与 Lombard 控制负相关,不能用来选型**:K=8 CV 最好(2.9332)
   但 dB 条件在声学输出上几乎失效(A 集 rms Δ −0.03 dB ≈ 零响应,方向 ~0.5 =
   随机水平)。K=8 的 8 个前缀退化成了"语料风格锚"(CER/SIM 正常、且仍显著好于
   none 基线),但不再携带可用的强度差异——容量给足后,模型选择用前缀降低 token
   预测损失而非编码条件。这直接验证了指标计划 §9"不要用 validation acc 选 ckpt"。
3. **内容与音色三模型全部无损**:条件合成 CER(A ~1.1%,B ~4-5%)与 SIM(~0.78)
   基本相同;CER_gap 均为负——**none(无前缀)基线反而更不稳**
   (A 集 bad>20% = 10.7%,B 集 14.7%),任意噪音前缀都会把零样本生成锚定到语料
   风格上。评 base 时要注意这一点。
4. **muted Lombard 的残余**:K=4 后最顽固的是 rms(A .36 / B .54)与 A 集
   centroid(.32);f0_mean 在 B 集到 .75-.84 但 A 集仍 ~.46-.49。方向命中率
   逐三元组口径下 0.6-0.75(比旧的类型级均值口径严格得多,数值不可直接对比旧报告)。

## 3. 遗留问题 / 下一步

- **为什么 K=8 会洗掉条件?**(最有价值的可解释性问题)建议:对 K=4/K=8 的 adapter
  输出做 prefix-wise dB probe(需扩展 probe 脚本支持 MLP adapter 与逐 token 分析),
  对比两者每个 token 的 dB 可解码性与 token 间冗余;并检查 K=8 其他 epoch。
- K=4 主线改进:rms 幅度(考虑显式 level embedding / 条件对比正则 /
  noise_dropout 退火)、A 集 F0(flow 侧条件化)。
- 数据扩展:read 语料并入训练(文本域×2)后重训 K=4。
- 可选综合分(NLS)与 slope_ratio 尚未实现(P1)。

## 4.5 可解释性补充(同日,tools/probe_prefix_tokens.py)

- **prefix-wise dB probe**:K=4/K=8 每个 token 位置的 dB 可解码性全部 ~0.995、
  SNR ~5,无 token 分工;K=1 的 dB 位移占 token 范数 17%,MLP 版仅 ~6%。
- **冗余度**:token 两两 CKA≈0.99、交叉预测 R²≈0.999(共享隐层的结构性冗余);
  但各 token 的 dB 轴两两近正交(|cos|≈0.01-0.03)。
- **生成端发散度**(verify_noise_llm,1 文本 5 条件):K=8 与 K=4 一样跨条件
  (含跨 dB)显著发散(ratio 0.02-0.29)。
- **机制结论**:K=8 失效不在 adapter 输出(信息完好)、也不是前缀被忽略
  (生成仍受扰动),而是"**有方差、无信号**"——扰动方向与 dB 未对齐,声学上
  平均为零。容量过大让优化器绕开了"利用 dB 结构降 loss"的解。
- 待验证(可选):抽 K=8 早期 epoch 做小规模声学评测,区分"从未学到"vs
  "学到后被 CE 优化冲掉"。
- **对 E-F1 的指导**:LM adapter 各 token 是冗余投影,无分工可借用 → flow 侧
  adapter 输入直接用 raw BEATs 768d,与 LM 侧彻底解耦。

## 4. 产物位置

- 报告:`eval_out/lombard_suite/<tag>/report.md`(tag = adapter_ep99 / k4_ep98 / k8_ep78)
- 明细:同目录 `synth_features.csv / asr*.csv / sim.csv / manifest*.csv`
- 合成音频:同目录 `wav/`(每模型 12800 条,命名 `{集}_{id}_{条件}_{音色}.wav`)
- 真实参照:`eval_out/lombard_suite/real_wav/{A,B}/` + `real_deltas.json`
- ckpt:`exp/cosyvoice3_noise_k4/llm/epoch_98_whole.pt`(当选)、
  `exp/cosyvoice3_noise_k8/llm/epoch_78_whole.pt`
