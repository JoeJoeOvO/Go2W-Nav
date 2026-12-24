# 模型部署

[接口约定](interfaces.md)列出观测、技能哈希和命令顺序。[运行时](runtime.py)严格检查机载 CUDA 11.4（运行时版本号 11040）和 TensorRT Python 绑定 `8.5.2.2`。构建需要 `/usr/src/tensorrt/bin/trtexec`，项目虚拟环境从 `/usr/lib/python3.8/dist-packages/tensorrt` 加载绑定。独立的模型校验只在 GPU 上核对导出参考值，不接管机器人。

## 已有设备换模型

[固定命令和顺序](../README.md)由 [swap.py](swap.py) 统一处理。默认工作区是仓库下的 `outputs/hardware/planner/`。环境变量 `GO2W_SWAP_DIR` 可指定独立工作区，同一流程各步应使用同一个目录。工作站可用 `GO2W_PYTHON` 指定解释器，未指定时优先用 `~/.local/share/Go2W-Parkour/sim-py310/bin/python`，找不到则用当前环境的 `python3`。

- `export 文件.pt` 对可信项目权重检查 V3、技能顺序与哈希、网络、训练配置和输入输出，用参考数据核验 ONNX。包内只有 `gait`、`climb`、`planner`。可用 `--sha256` 指定独立来源的已知摘要，未指定时以选中文件的实际摘要为准。导出失败会撤销待更新的选择，已安装的版本保持不变。
- `selected.json` 固定检查点、配置及整包清单的 SHA-256。选定的是导出快照，训练继续写入 `last.pt` 不会改变这个快照。若要用后来训练的版本，重新导出。默认 `simulate` 生成 `simulation.json`，记录模型与部署源码摘要和严格平地完整周期。其他地形结果单独写入 `terrain.json`。训练的终点停车配置仅记录，不会覆盖部署停车器。
- `update_model --dry-run` 在本地核对选择、回归结果、文件清单和预期包名。无记录、模型或部署代码变化、平地验证失败都会阻止更新。实际 `update_model` 依次调用 `infer_build`、`infer_setup`、`infer_check`、`control_build`、`insert_build`。校验失败即中止，机载入口在最后持锁切换，成功后更新电脑的 `hardware/loop.local`。若切换时连接中断，两端可能不同步，重新联网核对并重跑更新，禁止手改绑定绕过校验。

## 发布目录与 V4 手动构建

在电脑端使用完整的 Git 仓库，保留 `src/`、`configs/`、`models/skills/`、`models/planner/v4/` 与 `models/planner/v3/`。使用[主仓环境](../../pyproject.toml)，另装 ONNX 和 ONNX Runtime（导出端已解除对 `trimesh` 的运行依赖）。

在仓库根目录执行第一条命令即可离线导出，输出目录必须尚不存在。第二条命令才需要已配置的 `hardware/device.local`、临时 SSH 连接、机载 `.venv` 和私有目录 `/home/unitree/Go2W-Parkour/inference`。

```bash
# 默认导出 V3 双技能包，包含 gait、climb、flat、mixed。
PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B hardware/inference/export.py outputs/orin-export-v3
bash hardware/deploy.sh infer_build outputs/orin-export-v3
```

构建前脚本会先按白名单校验 `package.sha256` 中的完整文件集合与哈希，再上传至 Orin 构建 `trt-<16位摘要>`，请确认当前 ABI 对应的全部引擎（V4 为 6 个 `.engine`，V3 发布包为 4 个，单 Planner 包为 3 个 `.engine`）全部构建成功。将以下命令的 PACKAGE 换为打印的包名。每个版本独立保存，同名包和校验器仅在复核通过后复用，不覆盖原文件。只需复测时直接运行最后一行。

```bash
bash hardware/deploy.sh infer_setup PACKAGE
bash hardware/deploy.sh infer_check PACKAGE
```

[导出程序](export.py)默认读取 `models/planner/v3/manifest.json` 和 Gait、Climb 权重。若需 V4，在独立目录运行 `python -B hardware/inference/export.py outputs/orin-export-v4 --abi v4`，后续构建使用该目录及对应包名。V4 包含四个技能和 Mixed、PCDR Mixed 两个 Planner。

[参考输入](export_inputs.py)用于验证 PyTorch、ONNX 和 TensorRT 数值。包名由导出清单和构建脚本决定，清单记录导出时的 Git HEAD。请从干净的指定提交导出，保存导出目录并记录对应的包名。更新控制绑定的提交会改变 HEAD，重建控制程序时沿用已核验的包，无需为绑定改动重新导出。

现有模型绑定见 [control/model.py](../control/model.py)。有真实电机写入权限的平地入口强制要求 `backend='trt'` 且只接受 `/home/unitree/Go2W-Parkour/inference/trt-<16位摘要>` 下的已批准包（不接受环境变量改写路径或回退 ONNX）；工作站与 Sim2Sim 显式使用 `backend='onnx'`。禁止在运行中替换权重或自动选择最新包。
