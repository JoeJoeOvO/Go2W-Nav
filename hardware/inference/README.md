# 模型部署

[接口约定](interfaces.md)列出观测、技能哈希和命令顺序。[运行时](runtime.py)严格检查机载 CUDA 11.4（运行时版本号 11040）和 TensorRT Python 绑定 `8.5.2.2`。构建需要 `/usr/src/tensorrt/bin/trtexec`，项目虚拟环境从 `/usr/lib/python3.8/dist-packages/tensorrt` 加载绑定。独立的模型校验只在 GPU 上核对导出参考值，不接管机器人。

## 新设备或新包

在电脑端使用完整的 Git 仓库，保留 `src/`、`configs/`、`models/skills/`、`models/planner/v4/` 与 `models/planner/v3/`。使用[主仓环境](../../pyproject.toml)，另装 ONNX 和 ONNX Runtime（导出端已解除对 `trimesh` 的运行依赖）。

在仓库根目录执行第一条命令即可离线导出，输出目录必须尚不存在。第二条命令才需要已配置的 `hardware/device.local`、临时 SSH 连接、机载 `.venv` 和私有目录 `/home/unitree/Go2W-Parkour/inference`。

```bash
# 默认导出 V3 双技能包，包含 gait、climb、flat、mixed。
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B hardware/inference/export.py outputs/orin-export-v3
bash hardware/deploy.sh infer_build outputs/orin-export-v3
```

构建前脚本会先按白名单校验 `package.sha256` 中的完整文件集合与哈希，再上传至 Orin 构建 `trt-<16位摘要>`，请确认当前 ABI 对应的全部引擎（V4 为 6 个 `.engine`，V3 为 4 个 `.engine`）全部构建成功。将以下命令的 PACKAGE 换为打印的包名。每个版本独立保存，构建和安装遇到同名目录会退出，不覆盖原文件。只需复测时直接运行最后一行。

```bash
bash hardware/deploy.sh infer_setup PACKAGE
bash hardware/deploy.sh infer_check PACKAGE
```

[导出程序](export.py)默认读取 `models/planner/v3/manifest.json` 和 Gait、Climb 权重。若需 V4，在独立目录运行 `python -B hardware/inference/export.py outputs/orin-export-v4 --abi v4`，后续构建使用该目录及对应包名。V4 包含四个技能和 Mixed、PCDR Mixed 两个 Planner。

[参考输入](export_inputs.py)用于验证 PyTorch、ONNX 和 TensorRT 数值。包名由导出清单和构建脚本决定，清单记录导出时的 Git HEAD。请从干净的指定提交导出，保存导出目录并记录对应的包名。更新控制绑定的提交会改变 HEAD，重建控制程序时沿用已核验的包，无需为绑定改动重新导出。

现有模型绑定见 [control/model.py](../control/model.py)。有真实电机写入权限的平地入口强制要求 `backend='trt'` 且只接受 `/home/unitree/Go2W-Parkour/inference/trt-<16位摘要>` 下的已批准包（不接受环境变量改写路径或回退 ONNX）；工作站与 Sim2Sim 显式使用 `backend='onnx'`。禁止在运行中替换权重或自动选择最新包。
