# 模型部署

[接口约定](interfaces.md)列出观测、技能哈希和命令顺序。[运行时](runtime.py)严格检查机载 CUDA 11.4（运行时版本号 11040）和 TensorRT Python 绑定 `8.5.2.2`。构建需要 `/usr/src/tensorrt/bin/trtexec`，项目虚拟环境从 `/usr/lib/python3.8/dist-packages/tensorrt` 加载绑定。独立的模型校验只在 GPU 上核对导出参考值，不接管机器人。

## 新设备或新包

在电脑端使用完整的 Git 仓库，保留 `src/`、`configs/`、`models/skills/` 与 `models/planner/v3/`。使用[主仓环境](../../pyproject.toml)，另装 ONNX 和 ONNX Runtime。本次 CPU 导出验证使用 Python 3.10.20、PyTorch 2.7.0+cu128、NumPy 1.26.4、ONNX 1.21.0、ONNX Runtime 1.23.2。

在仓库根目录执行第一条命令即可离线导出，输出目录必须尚不存在。第二条命令才需要已配置的 `hardware/device.local`、临时 SSH 连接、机载 `.venv` 和私有目录 `/home/unitree/Go2W-Parkour/inference`。

```bash
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B hardware/inference/export.py outputs/orin-export
bash hardware/deploy.sh infer_build outputs/orin-export
```

构建会打印包名 `trt-<16位摘要>`，先确认四个引擎全部构建成功。将以下命令的 PACKAGE 换为打印的包名。每个版本独立保存，构建和安装遇到同名目录会退出，不覆盖原文件。只需复测时直接运行最后一行。

```bash
bash hardware/deploy.sh infer_setup PACKAGE
bash hardware/deploy.sh infer_check PACKAGE
```

[导出程序](export.py)读取仓库发布清单中的 Gait、Climb、Flat 和 Mixed 权重。[参考输入](export_inputs.py)用于验证 PyTorch、ONNX 和 TensorRT 数值。包名由导出清单和构建脚本决定，清单记录导出时的 Git HEAD。请从干净的指定提交导出，保存导出目录并记录对应的包名。更新控制绑定的提交会改变 HEAD，重建控制程序时沿用已核验的包，无需为绑定改动重新导出。

现有模型绑定见 [control/model.py](../control/model.py)。新包核验通过后，将其中的包名与构建输出核对，若不同则显式更新绑定，再依次构建控制依赖和平地程序。平地执行使用 Mixed、Gait 和 Climb。禁止在运行中替换权重或自动选择最新包。
