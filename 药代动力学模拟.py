import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import lognorm, norm, uniform

# 设置随机种子以确保结果可重现
np.random.seed(42)

# 药物动力学参数（典型值）
D = 100  # 给药剂量 (mg)
F = 0.8  # 生物利用度
k_a = 1.0  # 吸收速率常数 (h⁻¹)
V = 50  # 表观分布容积 (L)
k = 0.1  # 消除速率常数 (h⁻¹)

# 参数分布（对数正态分布通常用于生理参数）
param_distributions = {
    'D': lognorm(s=0.1, scale=np.exp(np.log(D))),  # 剂量变异
    'F': lognorm(s=0.05, scale=np.exp(np.log(F))),  # 生物利用度变异
    'k_a': lognorm(s=0.2, scale=np.exp(np.log(k_a))),  # 吸收速率变异
    'V': lognorm(s=0.15, scale=np.exp(np.log(V))),  # 分布容积变异
    'k': lognorm(s=0.1, scale=np.exp(np.log(k)))  # 消除速率变异
}

# 时间点设置
t = np.linspace(0, 24, 100)  # 0到24小时，每0.24小时一个点

def concentration(t, D, F, k_a, V, k):
    """计算给定时间点的药物浓度"""
    return (D * F * k_a) / (V * (k_a - k)) * (np.exp(-k * t) - np.exp(-k_a * t))

# 蒙特卡洛模拟
n_simulations = 1000  # 模拟次数

# 存储所有模拟结果
all_concentrations = np.zeros((n_simulations, len(t)))

for i in range(n_simulations):
    # 从分布中抽样参数
    D_sample = param_distributions['D'].rvs()
    F_sample = param_distributions['F'].rvs()
    k_a_sample = param_distributions['k_a'].rvs()
    V_sample = param_distributions['V'].rvs()
    k_sample = param_distributions['k'].rvs()
    
    # 计算浓度曲线
    conc = concentration(t, D_sample, F_sample, k_a_sample, V_sample, k_sample)
    all_concentrations[i, :] = conc

# 计算统计量
mean_concentration = np.mean(all_concentrations, axis=0)
median_concentration = np.median(all_concentrations, axis=0)
percentile_5 = np.percentile(all_concentrations, 5, axis=0)
percentile_95 = np.percentile(all_concentrations, 95, axis=0)

# 绘制结果
plt.figure(figsize=(12, 8))

# 绘制所有模拟曲线（透明度降低）
plt.plot(t, all_concentrations.T, color='blue', alpha=0.05, linewidth=0.5)

# 绘制统计曲线
plt.plot(t, mean_concentration, 'r-', linewidth=2, label='Mean Concentration')
plt.plot(t, median_concentration, 'g--', linewidth=2, label='Median Concentration')
plt.plot(t, percentile_5, 'b:', linewidth=1.5, label='5th Percentile')
plt.plot(t, percentile_95, 'b:', linewidth=1.5, label='95th Percentile')

# 添加标签和标题
plt.xlabel('Time (hours)', fontsize=12)
plt.ylabel('Drug Concentration (mg/L)', fontsize=12)
plt.title('Monte Carlo Simulation of Drug Concentration over Time\nOne-Compartment Pharmacokinetic Model', fontsize=14)
plt.legend(fontsize=10)
plt.grid(True, linestyle='--', alpha=0.7)

# 添加面积填充
plt.fill_between(t, percentile_5, percentile_95, color='blue', alpha=0.2, label='90% Confidence Interval')

# 显示图表
plt.tight_layout()
plt.show()

# 计算并显示关键药代动力学指标
c_max = np.max(mean_concentration)
t_max = t[np.argmax(mean_concentration)]
auc = np.trapz(mean_concentration, t)

print(f"Mean Cmax: {c_max:.2f} mg/L at {t_max:.1f} hours")
print(f"Mean AUC (0-24h): {auc:.2f} mg·h/L")