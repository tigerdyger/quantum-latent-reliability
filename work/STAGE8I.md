# 阶段 8I：本地 ZIP 与解包核验

[新版 SC4001_Group183.zip](../submission/SC4001_Group183_20261108_v5/SC4001_Group183.zip)按[精简清单](submission-code-trim-20261108/package-manifest.json)生成，含 97 个文件，大小为 1,167,954 字节。包内包含报告 PDF、代码与测试、冻结配置、紧凑结果和英文复现说明。AI 声明保留在报告封面。

ZIP 的 SHA-256：`234b9e521ca784570056fe7aad7b0a1ceda48c31551fda4900cec7ce5796484c`。

## 核验

CRC 检查通过；包内路径集合、逐文件大小及 SHA-256 与原清单完全一致，解包文件逐字节匹配。独立审查确认无缺失、多余、重复、穿越路径、符号链接或加密条目。环境、权重、快照数组、课程原件和缓存未进入 ZIP。

v5 解包后的 `code/` 目录使用阶段 8H 新建的固定依赖环境，实际通过 288 项实验测试和 5 项历史回归；三张报告图和两张表均从包内代码成功生成。报告 PDF 与已审阅版本逐字节相同，其正文 9 页、全篇 12 页及版式证据沿用阶段 8G 的实际编译与渲染检查。

按用户要求，提交包移除文献挖掘入口、第三方检索模块、检索记录及其 18 项专属测试，共 57 个文件。仓库中的原始归档保持原样；物理数据生成、训练、评价、图表和封存依赖均保留。

独立 AI 声明和报告排版源文件已从提交包移除。v5 继续移除未使用的开发配置、阶段 5 绘图入口和五份重复历史 CSV；保留三份完整结果汇总及表 2 核对所需的最终指标 CSV。其余 97 个文件与 v4 逐字节相同。

测试、历史试跑和冻结源码副本参与现有复现流程；图 3 直接调用阶段 6 绘图模块，均保留。本地原件和此前各版 ZIP 保留，提交使用上面的新版 ZIP。

## 复建与证据

[打包脚本](../tools/package_submission.py)读取显式清单，先核对全部源文件，再创建 ZIP 并解包验证；输出目录须为新目录。从仓库根目录执行：

```sh
python3 tools/package_submission.py \
  --manifest work/submission-code-trim-20261108/package-manifest.json \
  --output submission/reproduction-01
```

- [打包与逐文件验证](submission-code-trim-20261108/package-verification.json)。
- [解包源码的真实测试凭据](submission-code-trim-20261108/extracted-pretest/pretest.json)，原始日志保留在同目录。
- [本轮精简核验](submission-code-trim-20261108/verification.json)与[移除清单](submission-code-trim-20261108/removed-files.json)。
- [交回课程主窗口的说明](FINAL_HANDOFF.md)。

本地保留 v5 ZIP。LI Shaokang 于 2026-11-10 确认已在 NTULearn 提交成功。
