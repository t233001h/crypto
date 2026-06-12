#!/usr/bin/env python3
"""
randomness_tests.py — 随机数统计分布测评工具
用法: python randomness_tests.py <csv_file> <N>
csv文件格式: 两列，第一行为 "key value"，第一列为序号，第二列为随机整数 [0, N-1]
"""

import sys
import csv
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# --------------------------- 数据读取 ---------------------------
def load_data(filepath):
    """读取CSV文件，返回一维数组的随机数序列。"""
    data = []
    try:
        with open(filepath, 'r') as f:
            reader = csv.reader(f)
            header = next(reader, None)  # 跳过第一行标题
            for row in reader:
                if len(row) >= 2:
                    # 第二列为随机数，跳过可能的空行
                    try:
                        val = int(row[1].strip())
                        data.append(val)
                    except ValueError:
                        continue
    except Exception as e:
        print(f"读取文件失败: {e}")
        sys.exit(1)
    if len(data) == 0:
        print("错误: 文件中没有有效数据。")
        sys.exit(1)
    return np.array(data, dtype=int)

# ----------------------- 检验函数 -----------------------
def chi_squared_frequency_test(data, N, alpha=0.01):
    """
    卡方频率检验: 检验每个数出现频率是否均匀。
    返回: (statistic, p_value, pass_bool)
    """
    observed = np.bincount(data, minlength=N)
    expected = np.full(N, len(data) / N)
    # 忽略期望频数为0的情况 (如果样本太小，期望<5会有警告，但chisquare能处理)
    chi2, p = stats.chisquare(f_obs=observed, f_exp=expected)
    return chi2, p, p >= alpha

def gap_test(data, N, alpha=0.01):
    """
    间隔分布检验: 提取所有数字重复出现的间隔，检验是否符合几何分布(p=1/N)。
    返回: (statistic, p_value, pass_bool)
    """
    # 记录每个数字上一次出现的位置
    last_pos = np.full(N, -1, dtype=int)
    gaps = []
    for idx, val in enumerate(data):
        if last_pos[val] != -1:
            gap = idx - last_pos[val] - 1  # 中间间隔的其他数字个数
            gaps.append(gap)
        last_pos[val] = idx

    if len(gaps) < 20:  # 样本太少，无法做卡方拟合
        return np.nan, 0.0, False

    gaps = np.array(gaps)
    # 计算理论几何分布概率 p * (1-p)^k
    p = 1.0 / N
    max_gap = np.max(gaps)
    # 分组: 间隔0,1,2,...直到某一组后合并
    # 确保每个组的期望频数 >= 5
    bins = []
    expected_freq = []
    cum_expected = 0.0
    cum_obs = 0
    total_gaps = len(gaps)
    for k in range(max_gap + 1):
        prob = p * ((1 - p) ** k)
        exp_k = total_gaps * prob
        if exp_k < 5 and k != max_gap:
            # 如果期望太小，合并到下一组
            cum_expected += exp_k
            cum_obs += np.sum(gaps == k)
            continue
        else:
            # 当前组开始新的一组，先处理累积的
            if cum_expected > 0:
                bins.append(cum_obs)
                expected_freq.append(cum_expected)
            bins.append(np.sum(gaps == k) + (0 if cum_expected == 0 else 0))
            expected_freq.append(exp_k)
            cum_expected = 0.0
            cum_obs = 0
    # 最后如果还有剩余，合并到最后一组
    if cum_expected > 0:
        # 合并到最后一个已有的组
        if bins:
            bins[-1] += cum_obs
            expected_freq[-1] += cum_expected
        else:
            bins.append(cum_obs)
            expected_freq.append(cum_expected)

    # 转成numpy数组
    observed_bins = np.array(bins, dtype=float)
    expected_bins = np.array(expected_freq, dtype=float)
    # 防止除零
    observed_bins = np.maximum(observed_bins, 0)
    expected_bins = np.maximum(expected_bins, 1e-10)
    chi2, p = stats.chisquare(f_obs=observed_bins, f_exp=expected_bins)
    return chi2, p, p >= alpha

def serial_test(data, N, alpha=0.01):
    """
    序列检验 (两两数对): 统计相邻对出现频率是否均匀。
    返回: (statistic, p_value, pass_bool)
    """
    if len(data) < 2:
        return np.nan, 0.0, False
    pairs = data[:-1] * N + data[1:]  # 编码成 flat index
    observed = np.bincount(pairs, minlength=N*N)
    expected = np.full(N*N, (len(data)-1) / (N*N))
    chi2, p = stats.chisquare(f_obs=observed, f_exp=expected)
    return chi2, p, p >= alpha

def runs_test(data, N, alpha=0.01):
    """
    游程检验: 按中位数分为两类，计算游程数，检验随机性。
    返回: (statistic, p_value, pass_bool)
    """
    median = np.median(data)
    binary = (data > median).astype(int)
    n1 = int(np.sum(binary))          # 转换为Python int
    n0 = len(binary) - n1
    if n1 == 0 or n0 == 0:
        return np.nan, 0.0, False

    # 计算游程数
    runs = 1 + np.sum(binary[1:] != binary[:-1])
    # 转为浮点防溢出
    n1_f, n0_f = float(n1), float(n0)
    total = n1_f + n0_f
    mu = (2.0 * n1_f * n0_f) / total + 1.0
    sigma_sq = (2.0 * n1_f * n0_f * (2.0 * n1_f * n0_f - total)) / (total * total * (total - 1.0))
    if sigma_sq <= 0:
        return np.nan, 0.0, False
    z = (runs - mu) / np.sqrt(sigma_sq)
    p = 2.0 * stats.norm.sf(abs(z))  # 双侧检验
    return z, p, p >= alpha
def birthday_spacings_test(data, N, m=512, alpha=0.01):
    """
    生日间距检验: 将序列分成若干段，每段m个点，统计最小间距的分布。
    适用于检测随机数生成器的细微偏差。
    参数 m: 每段样本点数，建议 m ≈ 2*sqrt(N) 或 2^10。
    返回: (chi2_stat, p_value, pass_bool)
    """
    n = len(data)
    if n < m:
        return np.nan, 0.0, False
    # 分段数
    num_blocks = n // m
    if num_blocks < 5:
        return np.nan, 0.0, False

    # 提取所有块的数据，形状 (num_blocks, m)
    blocks = data[:num_blocks * m].reshape(num_blocks, m)
    min_spacings = []
    for block in blocks:
        # 生成 m 个 [0,1) 的浮点值 (等价于 x/N)
        points = np.sort(block.astype(np.float64) / N)
        # 计算相邻点的间距，并考虑环形间距 (最后一个与第一个)
        spacings = np.diff(points)
        circular = 1.0 - points[-1] + points[0]
        all_spacings = np.concatenate([spacings, [circular]])
        min_spacing = np.min(all_spacings)
        min_spacings.append(min_spacing)

    min_spacings = np.array(min_spacings)
    # 将最小间距做归一化，使其在均匀下近似服从指数分布 λ = m*(m-1)/2
    lam = m * (m - 1) / 2.0
    normalized = min_spacings * lam
    # 对归一化间距分组做卡方拟合，理论分布为指数(1)
    # 分组边界: 0, 0.5, 1, 1.5, 2, ∞ 之类，确保期望频数 ≥ 5
    bins = [0, 0.5, 1.0, 1.5, 2.0, np.inf]
    observed, _ = np.histogram(normalized, bins=bins)
    # 理论概率：P(X ≤ x) = 1 - exp(-x)  (指数分布 λ=1)
    expected_probs = []
    for i in range(len(bins)-1):
        low = bins[i]
        high = bins[i+1]
        prob = np.exp(-low) - np.exp(-high)
        expected_probs.append(prob)
    expected_probs = np.array(expected_probs)
    expected_freq = expected_probs * num_blocks
    # 确保最后一组期望≥5
    chi2, p = stats.chisquare(f_obs=observed, f_exp=expected_freq)
    return chi2, p, p >= alpha
# ------------------------- 绘图函数 -------------------------
def plot_frequency(data, N, filename='frequency_hist.png'):
    """绘制频率直方图与均匀期望线"""
    observed = np.bincount(data, minlength=N) / len(data)
    plt.figure(figsize=(10, 4))
    plt.bar(range(N), observed, color='skyblue', label='Observed')
    plt.axhline(y=1/N, color='red', linestyle='--', label=f'Expected (1/{N})')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.title('Chi-Square Frequency Test')
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_gaps(data, N, filename='gap_hist.png'):
    """绘制间隔直方图与理论几何分布对比"""
    last_pos = np.full(N, -1, dtype=int)
    gaps = []
    for idx, val in enumerate(data):
        if last_pos[val] != -1:
            gap = idx - last_pos[val] - 1
            gaps.append(gap)
        last_pos[val] = idx
    if not gaps:
        return
    gaps = np.array(gaps)
    max_gap = np.max(gaps)
    bins = np.arange(0, max_gap + 1.5) - 0.5
    plt.figure(figsize=(10, 4))
    plt.hist(gaps, bins=bins, density=True, alpha=0.7, label='Observed')
    p = 1/N
    x = np.arange(0, max_gap + 1)
    pmf = p * ((1-p)**x)
    plt.plot(x, pmf, 'ro-', label='Geometric PMF')
    plt.xlabel('Gap length')
    plt.ylabel('Probability')
    plt.title('Gap Distribution Test')
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_pairs_heatmap(data, N, filename='pairs_heatmap.png'):
    """绘制相邻数对频率热力图"""
    if len(data) < 2:
        return
    pairs_count = np.zeros((N, N), dtype=int)
    for i in range(len(data)-1):
        pairs_count[data[i], data[i+1]] += 1
    plt.figure(figsize=(8, 6))
    plt.imshow(pairs_count, cmap='viridis', origin='lower', aspect='auto')
    plt.colorbar(label='Count')
    plt.xlabel('Second value')
    plt.ylabel('First value')
    plt.title('Serial Test - Pair Counts Heatmap')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def plot_birthday_spacings(data, N, m=512, filename='birthday_spacings_hist.png'):
    """绘制生日间距检验的归一化最小间距直方图与指数分布对比"""
    n = len(data)
    if n < m:
        return
    num_blocks = n // m
    if num_blocks < 5:
        return
    blocks = data[:num_blocks * m].reshape(num_blocks, m)
    min_spacings = []
    for block in blocks:
        points = np.sort(block.astype(np.float64) / N)
        spacings = np.diff(points)
        circular = 1.0 - points[-1] + points[0]
        all_spacings = np.concatenate([spacings, [circular]])
        min_spacing = np.min(all_spacings)
        min_spacings.append(min_spacing)

    min_spacings = np.array(min_spacings)
    lam = m * (m - 1) / 2.0
    normalized = min_spacings * lam

    plt.figure(figsize=(10, 4))
    # 直方图密度显示
    plt.hist(normalized, bins=30, density=True, alpha=0.7, label='Normalized min spacing')
    x_vals = np.linspace(0, np.max(normalized), 200)
    plt.plot(x_vals, np.exp(-x_vals), 'r-', lw=2, label='Exp(1) PDF')
    plt.xlabel('Normalized minimum spacing')
    plt.ylabel('Density')
    plt.title('Birthday Spacings Test')
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
def plot_runs(data, filename='runs_plot.png'):
    """绘制游程分布图（可选，按中位数二值化后的波形片段）"""
    median = np.median(data)
    binary = (data > median).astype(int)
    # 显示前200个点的二值化序列
    length = min(200, len(binary))
    plt.figure(figsize=(10, 2))
    plt.step(range(length), binary[:length], where='mid')
    plt.yticks([0, 1], ['≤ median', '> median'])
    plt.xlabel('Index')
    plt.title(f'Runs Test - First {length} values after median split')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

# ------------------------- 主程序 -------------------------
def main():
    if len(sys.argv) != 3:
        print("用法: python randomness_tests.py <csv_file> <N>")
        sys.exit(1)

    filepath = sys.argv[1]
    try:
        N = int(sys.argv[2])
        if N <= 1:
            raise ValueError
    except ValueError:
        print("错误: N 必须是大于1的整数。")
        sys.exit(1)

    data = load_data(filepath)
    print(f"成功读取 {len(data)} 个随机数，范围 [0, {N-1}]")

    alpha = 0.01
    results = []

    # 检查样本量是否足够进行基本分析
    if len(data) < N:
        print("警告: 样本量小于N，频率检验可能不可靠。")
    if len(data) < 20:
        print("错误: 样本量过小，无法进行有效检验。")
        sys.exit(1)

    # 1. 卡方频率检验
    print("\n=== 1. 卡方频率检验 ===")
    chi2, p, ok = chi_squared_frequency_test(data, N, alpha)
    print(f"统计量 = {chi2:.4f}, p值 = {p:.6f}, 通过 = {ok}")
    results.append(("Chi-Square Frequency", chi2, p, ok))
    plot_frequency(data, N)

    # 2. 间隔分布检验
    print("\n=== 2. 间隔分布检验 ===")
    chi2_g, p_g, ok_g = gap_test(data, N, alpha)
    print(f"统计量 = {chi2_g:.4f}, p值 = {p_g:.6f}, 通过 = {ok_g}")
    results.append(("Gap Distribution", chi2_g, p_g, ok_g))
    plot_gaps(data, N)

    # 3. 序列检验
    print("\n=== 3. 序列检验 (相邻对) ===")
    chi2_s, p_s, ok_s = serial_test(data, N, alpha)
    print(f"统计量 = {chi2_s:.4f}, p值 = {p_s:.6f}, 通过 = {ok_s}")
    results.append(("Serial (Pairs)", chi2_s, p_s, ok_s))
    plot_pairs_heatmap(data, N)

    # 4. 游程检验
    print("\n=== 4. 游程检验 ===")
    z_r, p_r, ok_r = runs_test(data, N, alpha)
    print(f"统计量(Z) = {z_r:.4f}, p值 = {p_r:.6f}, 通过 = {ok_r}")
    results.append(("Runs", z_r, p_r, ok_r))
    plot_runs(data)

       # 5. 生日间距检验
    print("\n=== 5. 生日间距检验 ===")
    # m 建议取512, 若样本量不够可自动缩小
    m = min(512, len(data)//10) if len(data) >= 5120 else max(1, len(data)//10)
    chi2_bd, p_bd, ok_bd = birthday_spacings_test(data, N, m=m, alpha=alpha)
    print(f"统计量 = {chi2_bd:.4f}, p值 = {p_bd:.6f}, 通过 = {ok_bd}")
    results.append(("Birthday Spacings", chi2_bd, p_bd, ok_bd))
    plot_birthday_spacings(data, N, m=m)

    # 汇总报告
    print("\n===== 汇总测试报告 =====")
    print(f"显著性水平 α = {alpha}")
    print(f"{'测试名称':<30} {'统计量':>10} {'p值':>12} {'通过':>6}")
    print("-" * 65)
    for name, stat, pv, ok in results:
        print(f"{name:<30} {stat:>10.4f} {pv:>12.6f} {'是' if ok else '否':>6}")

    print("\n所有图表已保存为 PNG 文件。")

if __name__ == "__main__":
    main()