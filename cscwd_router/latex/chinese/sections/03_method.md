## 3 人物条件化空间路由

### 3.1 任务定义与总体框架

给定单帧 RGB 图像 $I$ 及其查询头框集合 $\mathcal B=\{b_i\}_{i=1}^{N}$，模型预测各人物的注视热图 $\widehat M_i\in[0,1]^{64\times64}$；对于包含画外注视的任务，另输出画内概率 $\widehat p_i$。如图〈FIG_ROUTING_OVERVIEW〉(a) 所示，我们将冻结的 DINOv3 编码器 [@simeoni2025dinov3] 划分为共享全图前段与共享稀疏后段。前段对完整图像执行至路由层 $r$，得到 $P=H_pW_p$ 个空间 patch 的原始激活 $T^{(r)}\in\mathbb R^{P\times C}$。经层归一化得到的特征 $F^{(r)}=\operatorname{LN}(T^{(r)})$ 用于预测人物支持分布，原始激活则保留供后段收集与网格回填使用。路由器产生大小为 $K$ 的共同位置集合，选中位置继续执行深层编码；恢复完整网格后，由逐人解码器生成预测。推理输入仅包含图像与真实头框。

### 3.2 人物条件化空间支持分布

路由器从同一中层网格提取场景与人物信息，如图〈FIG_ROUTING_OVERVIEW〉(b) 左侧所示。将归一化头框 $b_i$ 栅格化为二值区域 $H_i(p)$，其中心与宽高记为 $(c_i^x,c_i^y,w_i^b,h_i^b)$。对于网格位置 $p$ 的归一化坐标 $(x_p,y_p)$，定义头部池化外观与六维相对几何：

$$
\begin{aligned}
h_i&=\frac{\sum_p H_i(p)F^{(r)}(p)}{\sum_p H_i(p)},\\
G_i(p)&=[\Delta x_i,\Delta y_i,|\Delta x_i|,|\Delta y_i|,w_i^b,h_i^b],
\end{aligned}
\tag{1}
$$

其中 $\Delta x_i=x_p-c_i^x$，$\Delta y_i=y_p-c_i^y$。三路投影将场景、头部外观与四维头框坐标、相对几何映射到共同的 $d=256$ 维空间，经融合与共享打分网络产生空间分布：

$$
\begin{aligned}
z_i(p)&=\psi\!\left(\tanh\!\left[\phi_s(F^{(r)}(p))+\phi_h([h_i;b_i])+\phi_g(G_i(p))\right]\right),\\
s_i(p)&=\frac{\exp(z_i(p)/\tau)}{\sum_{p'}\exp(z_i(p')/\tau)}.
\end{aligned}
\tag{2}
$$

这里 $\phi_s$ 为场景线性投影，$\phi_h$ 和 $\phi_g$ 分别为头部与几何投影，$\psi$ 为逐位置打分网络，$\tau$ 为温度。所有人物共享这些参数。支持分布 $s_i$ 提供与查询人物相关的位置排序，头部外观直接由共享中层表示池化获得。

### 3.3 固定预算下的多人聚合与选择

为在同一条深层路径中服务多个人物，先对人物支持分布逐位置取最大值。记头部区域并集为 $H_{\mathcal B}(p)=\max_i H_i(p)$，固定全局探索位置的二值指示为 $E(p)$，则共同选择为

$$
\begin{aligned}
u(p)&=\max_i s_i(p),\\
q(p)&=u(p)+\lambda_h H_{\mathcal B}(p)+\lambda_e E(p),\\
\mathcal S&=\operatorname{TopK}_{p}\,q(p),\qquad |\mathcal S|=K.
\end{aligned}
\tag{3}
$$

如图〈FIG_ROUTING_OVERVIEW〉(b) 右侧所示，max 聚合保留各人物的高分区域进入共同排序的机会，分数不因人物数增加而简单累加。选择前的 $u$ 保持 max 聚合值，不再归一化。头部与探索位置通过加分获得保留优先级，均计入总预算；即使优先位置超过预算，也仍按最终分数截取 $K$ 个位置。本文采用 $\lambda_h=3$、$\lambda_e=2$，并沿展平网格等间隔设置 8 个固定探索位置。

单人物时 $u=s_1$，多人时仍只执行一次 Top-K。512×512 输入对应 32×32 网格，K50 取 $K=512$，即 1024 个空间 patch 的一半。索引集合 $\mathcal S$ 与其网格表示 $m_{\mathcal S}(p)=\mathbf 1[p\in\mathcal S]$ 对应图中的索引与共享 mask。人物数增加时，固定的是后段空间预算，逐人支持预测与解码仍随查询执行。

### 3.4 共享稀疏编码、网格恢复与逐人解码

根据 $\mathcal S$ 从 $T^{(r)}$ 收集空间 token，并同步收集原位置对应的二维旋转位置编码（RoPE），进入共享稀疏后段。编码器的 5 个特殊 token 完整保留，因此 K50 的后段序列包含 512 个空间 token 与 5 个特殊 token。全图前段与稀疏后段均为每图执行一次，后段所有深层 blocks 使用同一空间集合。

设 $D^{(\ell)}(p)$ 为选中位置在深层 $\ell$ 的原始激活。为保留逐人空间解码所需的网格，在每个深层取样点执行图〈FIG_ROUTING_OVERVIEW〉(c) 的回写与归一化：

$$
T^{(\ell)}(p)=
\begin{cases}
D^{(\ell)}(p),&p\in\mathcal S,\\
T^{(r)}(p),&p\notin\mathcal S,
\end{cases}
\qquad
F^{(\ell)}=\operatorname{LN}(T^{(\ell)}).
\tag{4}
$$

同一 $\mathcal S$ 指定收集和回写位置；未选位置保留路由层信息，选中位置获得更深的特征更新。ViT-B 在 block 5 后路由，取层集合为 $\mathcal J_B=\{2,5,8,11\}$；ViT-L 在 block 11 后路由，取 $\mathcal J_L=\{5,11,17,23\}$，层号均从 0 开始。前两层保留全网格，后两层按式（4）恢复，四层均具有相同空间分辨率。

我们沿用四层直接通道拼接与投影作为解码基础配置，记相应取层集合为 $\mathcal J$。如图〈FIG_ROUTING_OVERVIEW〉(a) 的逐人计算区所示，四层网格先复制到人物维度，记为 $F_i^{(\ell)}$，再执行

$$
\begin{aligned}
X_i&=\operatorname{Proj}\!\left(\operatorname{Concat}_{c}\{F_i^{(\ell)}:\ell\in\mathcal J\}\right),\\
(\widehat M_i,\widehat p_i)&=\mathcal D_\theta(X_i,b_i).
\end{aligned}
\tag{5}
$$

其中 $\operatorname{Proj}$ 为输出 256 通道的 $1\times1$ 投影，$\mathcal D_\theta$ 沿用人物位置提示与轻量 Transformer 解码思路 [@ryan2025gaze]，加入空间位置及头框嵌入后输出热图；VAT 通过额外状态 token 与分类头输出画内概率。共享执行覆盖视觉编码前段与稀疏后段，投影和解码对各人物分别执行。

### 3.5 训练目标与分阶段优化

支持分布通过目标区域覆盖学习位置排序。将 GT 注视热图以区域平均下采样至路由网格，记为 $\overline M_i$，并以峰值的 5% 为阈值确定目标邻域 $\Omega_i$。对训练 batch 中具有有效画内目标的人物集合 $\mathcal V$，覆盖损失为

$$
\mathcal L_{\mathrm{cov}}=
-\frac{1}{\max(1,|\mathcal V|)}
\sum_{i\in\mathcal V}
\log\max\!\left(\varepsilon,\sum_{p\in\Omega_i}s_i(p)\right).
\tag{6}
$$

该目标鼓励支持分布在目标邻域内分配概率质量。为调节分布的有效支持范围，训练时另由 $\bar u(p)=u(p)/\sum_{p'}u(p')$ 计算熵对应的有效支持比例，得到

$$
\begin{aligned}
a(I)&=\frac{\exp\!\left[-\sum_p\bar u(p)\log\bar u(p)\right]}{P},\\
\mathcal L_{\mathrm{route}}&=\mathcal L_{\mathrm{cov}}
+\lambda_b\,\mathbb E_I\!\left[(a(I)-\rho)^2\right],\qquad \rho=K/P.
\end{aligned}
\tag{7}
$$

期望在 batch 图像上取均值，$\varepsilon$ 为数值稳定下限。这里的归一化仅用于训练正则，推理选择仍使用式（3）；实际空间预算由 Top-K 直接保证。任务损失采用热图二元交叉熵，并在 VAT 上加入画内／画外二元交叉熵：

$$
\mathcal L_{\mathrm{task}}=\mathcal L_{\mathrm{heat}}+
\lambda_{\mathrm{io}}\mathcal L_{\mathrm{io}},
\tag{8}
$$

其中热图项仅对画内人物取均值，分类项对全部人物取均值；GazeFollow 取 $\lambda_{\mathrm{io}}=0$，VAT 取 1。骨干在整个训练过程中保持冻结。GazeFollow 首先以 $\mathcal L_{\mathrm{route}}$ 训练路由器，再固定路由器、以 $\mathcal L_{\mathrm{task}}$ 适配稀疏路径下的解码器。VAT 继承相应的 GF 路由器与热图解码器，新增 in/out 模块，先固定路由器适配预测模块，后续以 $\mathcal L_{\mathrm{task}}+\lambda_r\mathcal L_{\mathrm{route}}$ 更新任务模块。由于 Top-K 产生离散索引，路由器通过软支持分布的路由损失获得梯度，定位损失用于适配选定路径下的解码器。
