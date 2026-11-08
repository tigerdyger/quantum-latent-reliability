# 阶段 8I：本地 ZIP 与解包核验

[SC4001_Group183.zip](../submission/SC4001_Group183_20261108/SC4001_Group183.zip)按阶段 8H 的 167 项清单生成，大小为 2,142,134 字节。包内包含报告 PDF、代码与测试、冻结配置、紧凑结果、英文复现说明、AI 声明，以及可单独编译的报告源文件。

ZIP 的 SHA-256：`c1086314f8ae38c33233447ccbddd05c6b867c563adc8bebdda333049fa8ecfa`。

## 核验

CRC 检查通过；包内路径集合、逐文件大小及 SHA-256 与原清单完全一致，解包文件逐字节匹配。独立审查确认无缺失、多余、重复、穿越路径、符号链接或加密条目。环境、权重、快照数组、课程原件和缓存未进入 ZIP。

使用阶段 8H 新建的固定依赖环境，从解包后的 `code/` 目录实际通过 306 项测试和 5 项历史回归。该检查运行的是包内源码，未追加正式训练或最终评价。报告 PDF 与已审阅版本逐字节相同，其正文 9 页、全篇 12 页及版式证据沿用阶段 8G 的实际编译与渲染检查。

附带文献归档 README 的两处历史文档链接未随包附带；它们不参与测试或主复现流程，原归档文件保留不改。

## 复建与证据

[打包脚本](../tools/package_submission.py)读取显式清单，先核对全部源文件，再创建 ZIP 并解包验证；输出目录须为新目录。从仓库根目录执行：

```sh
python3 tools/package_submission.py \
  --manifest work/stage8h-delivery-20261108/package-manifest.json \
  --output submission/reproduction-01
```

- [打包与逐文件验证](stage8i-package-20261108/package-verification.json)。
- [解包源码的真实测试凭据](stage8i-package-20261108/extracted-pretest/pretest.json)，原始日志保留在同目录。
- [本轮核验汇总](stage8i-package-20261108/verification.json)与 [Git 状态](stage8i-package-20261108/git-status.json)。
- [交回课程主窗口的说明](FINAL_HANDOFF.md)。

ZIP 只保存在本地，未 push 或提交。最新课程要求由用户在课程主窗口复核。
