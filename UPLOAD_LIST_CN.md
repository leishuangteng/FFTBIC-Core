# GitHub 核心发布清单（2026-10-01）

本文件夹为独立副本，原项目文件未修改。

按用户指定使用 Ta 环境，运行前执行 `conda activate Ta`。环境依赖版本见 `ENVIRONMENT_REFERENCE.json`，在 Ta 中进行导入及数据完整性验证。

核心入口共 5 个：

1. `03_DeepLearning/code/run_four_model_strict_current2015.py`：四模型前向预测；需传入 README 中的五个种子才能复现五种子运行范围。
2. `02_Kspace_Channels/code/extratrees_againbic_pixel_to_low_order_channels_lnq_20260916.py`：峰位/lnQ 通道发现。
3. `02_Kspace_Channels/02_With_Variables/07_CD_CGamma_OLS_SR_p1_20260915/code/fit_cd_cgamma_peak_lnq_ols_sr_p1_20260915.py`：C_D/C_Gamma 分支拟合。
4. `03_DeepLearning/03_Inverse_Design/01_Spectrum_Kspace_Real_vs_Direct_7structures_67_Strict_20260915/code/train_inverse_reconstruction_7structures_67_strict.py`：三条逆向重建路线。
5. `03_DeepLearning/01_BIC_Window/Four_Model_Strict_Current2015_20260914_seed20260717/code/extract_strict_four_model_lnq_errors.py`：预测光谱 apparent lnQ 指标。

另带 `shared/code` 下 4 个递归依赖模块。只修改副本的项目根目录和公共代码定位，保留训练算法、损失、划分、超参数及数值数据。

数据包括：严格划分的实空间/K 空间各 3 个 NPZ、划分索引/清单/审计、2015 样本光谱源数据、C_D/C_Gamma 和数据定义。结果包括五种子前向指标及 20 个预测文件、三条逆向路线指标及 3 个预测文件、OLS 分支源表及峰位/lnQ ExtraTrees 表。

首页已重新编写，避免沿用旧说明中的“未训练”。补充 requirements、Git 忽略配置、Git LFS 配置、文件来源及 SHA-256 清单。

原始 MAT/529 阵列、原始数据构建脚本、随机划分、旧 invQ、补充消融/外部基线、权重和中间检查点未纳入首版。本包从已处理的严格划分数据开始复现。

GitHub 仓库： https://github.com/leishuangteng/FFTBIC-Core 。所属账号为 leishuangteng，设置为私有。数据通过 Git LFS 上传；克隆后可执行 `git lfs pull` 获取完整数组。
