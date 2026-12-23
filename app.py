import os
import io
import glob
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# 解决中文显示问题
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(
    page_title="聚类算法可视化网页",
    page_icon="📊",
    layout="wide"
)

st.title("📊 聚类算法可视化网页")
st.caption("支持本地数据集选择、K-Means、DBSCAN、层次聚类、肘部图、PCA 可视化和结果下载")


# =========================
# 1. 读取数据
# =========================
def read_csv_safe(file_path):
    """依次尝试常见中文编码，尽量避免乱码和 UnicodeDecodeError。"""
    encodings = ["utf-8", "gb18030", "gbk", "gb2312", "latin1"]

    for encoding in encodings:
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            return df, encoding
        except Exception:
            continue

    try:
        df = pd.read_csv(
            file_path,
            encoding="utf-8",
            encoding_errors="ignore"
        )
        return df, "utf-8(ignore)"
    except Exception as e:
        raise RuntimeError(f"文件读取失败：{e}")


def get_local_csv_files():
    """读取 app.py 所在目录下的 CSV 文件。"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    files = glob.glob(os.path.join(base_dir, "*.csv"))
    return sorted(files)


# =========================
# 2. 侧边栏：数据和参数
# =========================
with st.sidebar:
    st.header("⚙️ 参数设置")

    local_files = get_local_csv_files()
    local_file_names = [os.path.basename(f) for f in local_files]

    data_source = st.radio(
        "数据来源",
        ["本地 CSV 文件", "手动上传 CSV"],
        index=0
    )

    df = None
    used_encoding = None
    selected_file_path = None

    if data_source == "本地 CSV 文件":
        if local_file_names:
            selected_name = st.selectbox(
                "选择本地数据集",
                local_file_names
            )
            selected_file_path = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                selected_name
            )

            try:
                df, used_encoding = read_csv_safe(selected_file_path)
            except Exception as e:
                st.error(f"读取本地文件失败：{e}")
        else:
            st.warning("当前文件夹没有找到 CSV 文件。")

    else:
        uploaded_file = st.file_uploader(
            "上传 CSV 文件",
            type=["csv"]
        )

        if uploaded_file is not None:
            try:
                raw_bytes = uploaded_file.getvalue()

                for encoding in ["utf-8", "gb18030", "gbk", "gb2312", "latin1"]:
                    try:
                        df = pd.read_csv(
                            io.BytesIO(raw_bytes),
                            encoding=encoding
                        )
                        used_encoding = encoding
                        break
                    except Exception:
                        continue

                if df is None:
                    df = pd.read_csv(
                        io.BytesIO(raw_bytes),
                        encoding="utf-8",
                        encoding_errors="ignore"
                    )
                    used_encoding = "utf-8(ignore)"

            except Exception as e:
                st.error(f"上传文件读取失败：{e}")

    if df is not None:
        st.success(f"文件读取成功，使用编码：{used_encoding}")
        st.write(f"数据形状：{df.shape}")

        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()

        selected_features = st.multiselect(
            "选择用于聚类的数值特征",
            numeric_columns,
            default=numeric_columns
        )

        algorithm = st.selectbox(
            "选择聚类算法",
            ["K-Means", "DBSCAN", "层次聚类"]
        )

        random_state = st.number_input(
            "随机种子",
            min_value=0,
            max_value=9999,
            value=42,
            step=1
        )

        # K-Means 和层次聚类需要 K
        if algorithm in ["K-Means", "层次聚类"]:
            k = st.slider(
                "聚类数量 K",
                min_value=2,
                max_value=10,
                value=3,
                step=1
            )
        else:
            k = None

        # DBSCAN 参数
        if algorithm == "DBSCAN":
            eps = st.slider(
                "邻域半径 eps",
                min_value=0.01,
                max_value=10.0,
                value=0.5,
                step=0.01
            )
            min_samples = st.slider(
                "最小样本数 min_samples",
                min_value=2,
                max_value=20,
                value=5,
                step=1
            )
        else:
            eps = 0.5
            min_samples = 5

        # 数据量较大时抽样，防止页面卡顿
        max_sample = st.slider(
            "最大抽样数量",
            min_value=1000,
            max_value=50000,
            value=10000,
            step=1000
        )

        show_pca = st.checkbox("显示 PCA 二维散点图", value=True)
        show_centers = st.checkbox("显示各簇特征均值", value=True)

# =========================
# 3. 主页面
# =========================
if df is None:
    st.info("请在左侧选择本地 CSV 文件，或上传一个 CSV 文件。")
    st.stop()

if len(selected_features) < 2:
    st.warning("至少选择两个数值特征才能进行聚类。")
    st.stop()

# 原始数据预览
st.subheader("📋 原始数据预览")
st.dataframe(df.head(10), use_container_width=True)

# 构造聚类数据
X = df[selected_features].copy()

# 删除缺失值
X = X.dropna()

if len(X) < 2:
    st.warning("删除缺失值后数据太少，无法聚类。")
    st.stop()

# 抽样
if len(X) > max_sample:
    X_sample = X.sample(
        n=max_sample,
        random_state=int(random_state)
    ).copy()
    st.info(
        f"原始数据有 {len(X)} 条，为避免页面卡顿，"
        f"本次聚类使用随机抽样的 {len(X_sample)} 条。"
    )
else:
    X_sample = X.copy()

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sample)

# 颜色
colors = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf"
]


# =========================
# 4. K-Means 肘部图
# =========================
if algorithm == "K-Means":
    st.subheader("📈 肘部图确定 K 值")

    if st.button("计算肘部图"):
        with st.spinner("正在计算不同 K 值的 SSE，请稍等..."):
            sse_list = []
            k_range = range(2, 11)

            for current_k in k_range:
                km = KMeans(
                    n_clusters=current_k,
                    random_state=int(random_state),
                    n_init=10
                )
                km.fit(X_scaled)
                sse_list.append(km.inertia_)

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(list(k_range), sse_list, marker="o", linewidth=2)
            ax.set_xlabel("聚类数量 K")
            ax.set_ylabel("SSE / 簇内误差平方和")
            ax.set_title("K-Means 肘部图")
            ax.grid(True, alpha=0.3)

            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "肘部图中，曲线下降速度突然变慢的位置通常适合作为 K 值。"
                "最终仍需结合轮廓系数和实际业务含义判断。"
            )


# =========================
# 5. K-Means 迭代过程动图
# =========================
if algorithm == "K-Means":
    st.subheader("🎬 K-Means 迭代过程")

    if st.button("播放 K-Means 迭代过程"):
        from PIL import Image

        with st.spinner("正在生成迭代过程图片..."):
            # 动图只使用较少样本，避免计算过慢
            anim_size = min(1000, len(X_scaled))
            anim_indices = np.random.RandomState(int(random_state)).choice(
                len(X_scaled),
                size=anim_size,
                replace=False
            )
            X_anim = X_scaled[anim_indices]

            anim_centers = X_anim[
                np.random.RandomState(int(random_state)).choice(
                    len(X_anim),
                    k,
                    replace=False
                )
            ]

            frames = []

            for step in range(10):
                distances = np.sum(
                    (X_anim[:, None, :] - anim_centers[None, :, :]) ** 2,
                    axis=2
                )
                anim_labels = np.argmin(distances, axis=1)

                new_centers = np.array([
                    X_anim[anim_labels == c].mean(axis=0)
                    if np.any(anim_labels == c)
                    else anim_centers[c]
                    for c in range(k)
                ])

                pca_anim = PCA(n_components=2, random_state=int(random_state))
                X_anim_pca = pca_anim.fit_transform(X_anim)
                centers_pca = pca_anim.transform(new_centers)

                fig_anim, ax_anim = plt.subplots(figsize=(8, 6))

                for c in range(k):
                    mask = anim_labels == c
                    ax_anim.scatter(
                        X_anim_pca[mask, 0],
                        X_anim_pca[mask, 1],
                        s=20,
                        alpha=0.55,
                        color=colors[c % len(colors)],
                        label=f"簇 {c}"
                    )

                ax_anim.scatter(
                    centers_pca[:, 0],
                    centers_pca[:, 1],
                    s=180,
                    marker="X",
                    color="black",
                    label="聚类中心"
                )

                ax_anim.set_title(f"第 {step + 1} 次迭代")
                ax_anim.set_xlabel("主成分 1")
                ax_anim.set_ylabel("主成分 2")
                ax_anim.legend()
                ax_anim.grid(True, alpha=0.3)

                # 关键修复：先保存为 PNG 字节流，再转成 PIL 图片
                buf = io.BytesIO()
                fig_anim.savefig(buf, format="png", dpi=150)
                buf.seek(0)

                frame_image = Image.open(buf).copy()
                frames.append(frame_image)

                plt.close(fig_anim)

                if np.allclose(anim_centers, new_centers):
                    break

                anim_centers = new_centers

            st.image(
                frames,
                caption=[f"第 {i + 1} 次迭代" for i in range(len(frames))],
                use_column_width=True

            )

            st.success("已生成 K-Means 迭代过程图片，可逐帧查看。")


# =========================
# 6. 执行聚类
# =========================
st.subheader("🔍 聚类结果")

with st.spinner("正在执行聚类算法..."):
    if algorithm == "K-Means":
        model = KMeans(
            n_clusters=k,
            random_state=int(random_state),
            n_init=10
        )
        labels = model.fit_predict(X_scaled)
        centers = model.cluster_centers_

    elif algorithm == "DBSCAN":
        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )
        labels = model.fit_predict(X_scaled)
        centers = None

    else:
        model = AgglomerativeClustering(n_clusters=k)
        labels = model.fit_predict(X_scaled)
        centers = None

# 把聚类标签放回抽样数据
result_df = X_sample.copy()
result_df["聚类标签"] = labels

# 统计每个簇的样本数
cluster_counts = pd.Series(labels).value_counts().sort_index()

st.write("### 各簇样本数量")
count_df = pd.DataFrame({
    "聚类标签": cluster_counts.index,
    "样本数量": cluster_counts.values
})
st.dataframe(count_df, use_container_width=True)

# 轮廓系数：DBSCAN 可能存在噪声点 -1，需要至少两个有效簇
valid_mask = labels != -1
unique_labels = np.unique(labels[valid_mask])

if len(unique_labels) >= 2 and np.sum(valid_mask) >= 2:
    try:
        silhouette = silhouette_score(
            X_scaled[valid_mask],
            labels[valid_mask]
        )
        st.metric("轮廓系数", f"{silhouette:.4f}")
    except Exception:
        st.caption("当前数据无法计算轮廓系数。")
else:
    st.caption("有效簇数量不足，暂不计算轮廓系数。")

# 各簇特征均值
if show_centers:
    st.write("### 各簇特征均值")

    mean_df = result_df.groupby("聚类标签")[selected_features].mean()
    st.dataframe(mean_df, use_container_width=True)

    # K-Means 显示标准化后的聚类中心
    if algorithm == "K-Means" and centers is not None:
        st.write("### K-Means 标准化聚类中心")
        center_df = pd.DataFrame(
            centers,
            columns=selected_features,
            index=[f"簇 {i}" for i in range(k)]
        )
        st.dataframe(center_df, use_container_width=True)


# =========================
# 7. PCA 二维可视化
# =========================
if show_pca:
    st.subheader("🎨 PCA 二维聚类散点图")

    pca = PCA(n_components=2, random_state=int(random_state))
    X_pca = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(9, 6))

    unique_cluster_labels = np.unique(labels)

    for label in unique_cluster_labels:
        mask = labels == label

        if label == -1:
            color = "#000000"
            marker = "x"
            legend_name = "噪声点"
        else:
            color = colors[int(label) % len(colors)]
            marker = "o"
            legend_name = f"簇 {label}"

        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=25,
            alpha=0.55,
            color=color,
            marker=marker,
            label=legend_name
        )

    # K-Means 显示聚类中心
    if algorithm == "K-Means" and centers is not None:
        centers_pca = pca.transform(centers)
        ax.scatter(
            centers_pca[:, 0],
            centers_pca[:, 1],
            s=200,
            marker="X",
            color="black",
            label="聚类中心"
        )

    ax.set_xlabel(
        f"主成分 1（解释方差：{pca.explained_variance_ratio_[0] * 100:.2f}%）"
    )
    ax.set_ylabel(
        f"主成分 2（解释方差：{pca.explained_variance_ratio_[1] * 100:.2f}%）"
    )
    ax.set_title(f"{algorithm} 聚类结果 PCA 可视化")
    ax.legend()
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)


# =========================
# 8. 下载结果
# =========================
st.subheader("💾 下载聚类结果")

csv_data = result_df.to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="下载带聚类标签的 CSV",
    data=csv_data,
    file_name="聚类结果.csv",
    mime="text/csv"
)

st.success("聚类完成！可以查看图表，也可以下载带聚类标签的数据。")
