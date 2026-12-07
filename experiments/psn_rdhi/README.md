# PSN backbone RDHI experiments

独立实验目录，不导入或修改主仓库的 train.py、models 或 modules。
来源：https://github.com/fangwei123456/Parallel-Spiking-Neuron ，提交 2bfcba4fdb359b6295e2aa855771b35afb83ff29。
models.py、functions.py、myTransform.py及vendor/spikingjelly来自该项目cifar10dvs目录（该目录又基于TEBN）。保留上游源码注释。训练入口由上游train_vgg.py改编。

## 环境
建议使用独立虚拟环境，安装与CUDA匹配的torch、torchvision，以及numpy、tensorboard、scipy、tqdm。不要向原CLIF环境安装或替换SpikingJelly。本入口仅在自身进程中优先加载vendor中的上游修改版。
本机未安装torch：目前只完成语法/静态检查，前向、反向及训练尚未验证；不是86.10%的精确复现声明。

## 数据
PSN划分为每类编号0–99测试、100–999训练；这与原CLIF划分不同。不要覆盖原划分。
已有原始逐类NPZ帧时，可在Linux训练服务器上建立独立软链接目录：
```bash
python prepare_split.py --frames /data/original_frames -T 10 --data-dir /data/psn_rdhi
```
源帧必须确实是对应T、按事件数积分、PSN兼容的NPZ格式；不能仅重命名其他帧缓存。工具不移动源文件；创建events_np占位目录让上游使用已有帧，不能用于读取原始事件。若帧格式不同，请先用上游sj预处理。

## 训练
在本目录执行：
```bash
python train_rdhi.py --data-dir /data/psn_rdhi -b 32 --epochs 200 -method LIF -TET -T 10 -out_dir ./runs
python train_rdhi.py --data-dir /data/psn_rdhi -b 32 --epochs 200 -method RDHI -TET -T 10 -out_dir ./runs
```
保留PSN实际VGGPSN骨干的普通BN（合并批次与时间维）、池化、Dropout、随机裁剪/翻转及TET训练。两组神经元统一阈值1、保留系数0.5、不衰减当前输入、矩形替代梯度、detach软复位；这是我们的对照设置，不是上游硬复位LIF。RDHI每层一个softplus正值β，初始化0.1，p=1，历史状态不复位，融合结果不写回主状态。每次forward重置状态。
--rdhi-decay是保留系数而非CLIF时间常数；--rdhi-power可设0做固定融合；--rdhi-beta控制初值。-tau只作用于上游VGGSNN分支，不作用于LIF/RDHI。
上游命令及日志使用2GPU，当前单卡BN统计可能不同。先做短程前向/反向与基线训练验证，再开展正式对照。所有运行参数保存为run_args.json。
