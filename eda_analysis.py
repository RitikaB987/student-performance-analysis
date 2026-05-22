"""
==============================================================================
 Student Performance & Career Outcomes in India — Exploratory Data Analysis
 Complete EDA with Pandas, Matplotlib, Seaborn
 Generates 12+ publication-quality visualizations & insights
==============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os
import warnings
warnings.filterwarnings('ignore')

# ── Configuration ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
VIZ_DIR = os.path.join(BASE_DIR, "visualizations")
os.makedirs(VIZ_DIR, exist_ok=True)

# Premium color palette
COLORS = {
    'primary': '#6366F1',     # Indigo
    'secondary': '#8B5CF6',   # Violet
    'accent': '#EC4899',      # Pink
    'success': '#10B981',     # Emerald
    'warning': '#F59E0B',     # Amber
    'danger': '#EF4444',      # Red
    'info': '#06B6D4',        # Cyan
    'dark': '#1E293B',        # Slate-800
    'light': '#F8FAFC',       # Slate-50
    'gradient': ['#6366F1', '#8B5CF6', '#A78BFA', '#C4B5FD', '#DDD6FE'],
}

PALETTE_PLACED = ['#10B981', '#EF4444']  # Green for placed, Red for not
PALETTE_BRANCH = ['#6366F1', '#8B5CF6', '#A78BFA', '#EC4899', '#F472B6',
                  '#06B6D4', '#10B981', '#F59E0B', '#EF4444', '#64748B']

# ── Matplotlib Global Style ─────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0F172A',
    'axes.facecolor': '#1E293B',
    'axes.edgecolor': '#334155',
    'axes.labelcolor': '#E2E8F0',
    'text.color': '#E2E8F0',
    'xtick.color': '#94A3B8',
    'ytick.color': '#94A3B8',
    'grid.color': '#334155',
    'grid.alpha': 0.3,
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'figure.dpi': 150,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.facecolor': '#0F172A',
})


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1: LOAD & CLEAN DATA
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("  📊 STUDENT PERFORMANCE & CAREER OUTCOMES — EDA")
print("=" * 70)

raw_path = os.path.join(DATA_DIR, "student_performance_raw.csv")
if not os.path.exists(raw_path):
    print("❌ Dataset not found! Run generate_dataset.py first.")
    exit(1)

df = pd.read_csv(raw_path)
print(f"\n✅ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

# ── 1a. Data Info ────────────────────────────────────────────────────────────
print("\n" + "─" * 50)
print("📋 DATA OVERVIEW")
print("─" * 50)
print(f"\n  Columns: {list(df.columns)}")
print(f"\n  Data Types:")
print(df.dtypes.to_string())
print(f"\n  Missing Values:")
print(df.isnull().sum().to_string())
print(f"\n  Duplicated Rows: {df.duplicated().sum()}")

# ── 1b. Statistical Summary ─────────────────────────────────────────────────
print("\n" + "─" * 50)
print("📈 STATISTICAL SUMMARY (Numeric)")
print("─" * 50)
print(df.describe().round(2).to_string())

# ── 1c. Categorical Summary ─────────────────────────────────────────────────
print("\n" + "─" * 50)
print("📊 CATEGORICAL DISTRIBUTIONS")
print("─" * 50)
for col in ['Gender', 'Branch', 'College_Tier', 'Internship', 'Placement_Status']:
    print(f"\n  {col}:")
    counts = df[col].value_counts()
    for val, cnt in counts.items():
        pct = cnt / len(df) * 100
        print(f"    {val:30s} → {cnt:4d} ({pct:5.1f}%)")

# ── 1d. Create derived columns ──────────────────────────────────────────────
df['Is_Placed'] = (df['Placement_Status'] == 'Placed').astype(int)

skill_map = {'Beginner': 1, 'Intermediate': 2, 'Advanced': 3}
df['Python_Skill_Num'] = df['Python_Skill'].map(skill_map)
df['SQL_Skill_Num'] = df['SQL_Skill'].map(skill_map)
df['Excel_Skill_Num'] = df['Excel_Skill'].map(skill_map)
df['Total_Skill_Score'] = df['Python_Skill_Num'] + df['SQL_Skill_Num'] + df['Excel_Skill_Num']

df['Salary_Category'] = pd.cut(
    df['Salary_LPA'],
    bins=[-0.1, 0, 4, 8, 15, 50],
    labels=['Not Placed', '< 4 LPA', '4-8 LPA', '8-15 LPA', '15+ LPA']
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2: VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════

def save_fig(fig, name):
    path = os.path.join(VIZ_DIR, f"{name}.png")
    fig.savefig(path, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  💾 Saved: {path}")


# ── VIZ 1: CGPA Distribution by Placement ───────────────────────────────────
print("\n🎨 Generating Visualization 1: CGPA Distribution by Placement...")
fig, ax = plt.subplots(figsize=(10, 6))
for status, color, label in [('Placed', '#10B981', 'Placed'), ('Not Placed', '#EF4444', 'Not Placed')]:
    subset = df[df['Placement_Status'] == status]['CGPA']
    ax.hist(subset, bins=25, alpha=0.6, color=color, label=label, edgecolor='white', linewidth=0.5)
ax.axvline(df[df['Is_Placed']==1]['CGPA'].mean(), color='#10B981', linestyle='--', lw=2,
           label=f"Placed Mean: {df[df['Is_Placed']==1]['CGPA'].mean():.2f}")
ax.axvline(df[df['Is_Placed']==0]['CGPA'].mean(), color='#EF4444', linestyle='--', lw=2,
           label=f"Not Placed Mean: {df[df['Is_Placed']==0]['CGPA'].mean():.2f}")
ax.set_xlabel('CGPA')
ax.set_ylabel('Number of Students')
ax.set_title('CGPA Distribution — Placed vs Not Placed', fontsize=16, fontweight='bold', pad=15)
ax.legend(frameon=True, facecolor='#1E293B', edgecolor='#334155')
ax.grid(True, alpha=0.2)
save_fig(fig, "01_cgpa_distribution_placement")


# ── VIZ 2: CGPA vs Salary Scatter ───────────────────────────────────────────
print("🎨 Generating Visualization 2: CGPA vs Salary Correlation...")
placed = df[df['Is_Placed'] == 1].copy()

fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(
    placed['CGPA'], placed['Salary_LPA'],
    c=placed['Total_Skill_Score'], cmap='cool', s=50, alpha=0.7,
    edgecolors='white', linewidth=0.3
)
# Trend line
z = np.polyfit(placed['CGPA'], placed['Salary_LPA'], 1)
p = np.poly1d(z)
x_line = np.linspace(placed['CGPA'].min(), placed['CGPA'].max(), 100)
ax.plot(x_line, p(x_line), color='#F59E0B', linewidth=2.5, linestyle='--',
        label=f'Trend (slope={z[0]:.2f})')

corr = placed['CGPA'].corr(placed['Salary_LPA'])
ax.text(0.02, 0.95, f'Pearson r = {corr:.3f}', transform=ax.transAxes,
        fontsize=13, color='#F59E0B', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#1E293B', edgecolor='#F59E0B', alpha=0.9))

cbar = plt.colorbar(scatter, ax=ax, shrink=0.8, pad=0.02)
cbar.set_label('Total Skill Score (3-9)', color='#E2E8F0')
cbar.ax.yaxis.set_tick_params(color='#94A3B8')
plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#94A3B8')

ax.set_xlabel('CGPA')
ax.set_ylabel('Salary (LPA — Lakhs Per Annum)')
ax.set_title('CGPA vs Salary Offered (Placed Students)', fontsize=16, fontweight='bold', pad=15)
ax.legend(frameon=True, facecolor='#1E293B', edgecolor='#334155')
ax.grid(True, alpha=0.2)
save_fig(fig, "02_cgpa_vs_salary_scatter")


# ── VIZ 3: Branch-wise Placement Rates ──────────────────────────────────────
print("🎨 Generating Visualization 3: Branch-wise Placement Rates...")
branch_placement = df.groupby('Branch')['Is_Placed'].agg(['mean', 'count']).reset_index()
branch_placement.columns = ['Branch', 'Placement_Rate', 'Total']
branch_placement = branch_placement.sort_values('Placement_Rate', ascending=True)

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.barh(
    branch_placement['Branch'],
    branch_placement['Placement_Rate'] * 100,
    color=PALETTE_BRANCH[:len(branch_placement)],
    edgecolor='white', linewidth=0.5, height=0.65
)
for bar, rate, total in zip(bars, branch_placement['Placement_Rate'], branch_placement['Total']):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
            f'{rate*100:.1f}%  (n={total})',
            va='center', fontsize=10, color='#E2E8F0', fontweight='bold')

ax.set_xlabel('Placement Rate (%)')
ax.set_title('Branch-wise Placement Rates', fontsize=16, fontweight='bold', pad=15)
ax.set_xlim(0, 105)
ax.grid(True, axis='x', alpha=0.2)
save_fig(fig, "03_branch_placement_rates")


# ── VIZ 4: Skill Impact Analysis ────────────────────────────────────────────
print("🎨 Generating Visualization 4: Skill Impact on Placement...")
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
skill_cols = ['Python_Skill', 'SQL_Skill', 'Excel_Skill']
skill_titles = ['Python', 'SQL', 'Excel']
skill_colors = ['#6366F1', '#06B6D4', '#10B981']

for ax, col, title, color in zip(axes, skill_cols, skill_titles, skill_colors):
    skill_data = df.groupby(col)['Is_Placed'].mean().reindex(['Beginner', 'Intermediate', 'Advanced'])
    alphas = [0.4, 0.7, 1.0]
    for i, (level, val) in enumerate(skill_data.items()):
        ax.bar(level, val * 100, color=color, alpha=alphas[i],
               edgecolor='white', linewidth=0.5, width=0.6)
        ax.text(i, val * 100 + 1, f'{val*100:.1f}%', ha='center',
                fontsize=11, color='#E2E8F0', fontweight='bold')
    ax.set_title(f'{title} Skill', fontsize=14, fontweight='bold')
    ax.set_ylabel('Placement Rate (%)' if ax == axes[0] else '')
    ax.set_ylim(0, 100)
    ax.grid(True, axis='y', alpha=0.2)

fig.suptitle('Impact of Skills on Placement Rate', fontsize=18, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "04_skill_impact_placement")


# ── VIZ 5: Internship vs No Internship ──────────────────────────────────────
print("🎨 Generating Visualization 5: Internship vs No Internship...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 5a. Placement rate comparison
intern_placement = df.groupby('Internship')['Is_Placed'].mean()
bars = axes[0].bar(['No Internship', 'Internship'], intern_placement.values * 100,
                   color=['#EF4444', '#10B981'], edgecolor='white', linewidth=0.5, width=0.5)
for bar, val in zip(bars, intern_placement.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val*100:.1f}%', ha='center', fontsize=14, color='#E2E8F0', fontweight='bold')
axes[0].set_title('Placement Rate', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Placement Rate (%)')
axes[0].set_ylim(0, 100)
axes[0].grid(True, axis='y', alpha=0.2)

# 5b. Salary comparison (boxplot)
placed_intern = df[(df['Is_Placed'] == 1)].copy()
sns.boxplot(data=placed_intern, x='Internship', y='Salary_LPA',
            palette={'Yes': '#10B981', 'No': '#EF4444'},
            ax=axes[1], width=0.5, fliersize=3,
            boxprops=dict(edgecolor='white'),
            medianprops=dict(color='#F59E0B', linewidth=2))
axes[1].set_title('Salary Distribution (Placed Only)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Salary (LPA)')
axes[1].grid(True, axis='y', alpha=0.2)

# Stats annotation
for intern_val, x_pos in [('No', 0), ('Yes', 1)]:
    subset = placed_intern[placed_intern['Internship'] == intern_val]['Salary_LPA']
    if len(subset) > 0:
        axes[1].text(x_pos, axes[1].get_ylim()[1] * 0.92,
                     f'Median: ₹{subset.median():.1f}L\nMean: ₹{subset.mean():.1f}L',
                     ha='center', fontsize=9, color='#E2E8F0',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='#1E293B', edgecolor='#334155'))

fig.suptitle('Internship Impact Analysis', fontsize=18, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "05_internship_impact")


# ── VIZ 6: College Tier Analysis ────────────────────────────────────────────
print("🎨 Generating Visualization 6: College Tier Analysis...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
tier_order = ["Tier 1 (IIT/NIT/IIIT)", "Tier 2 (State Govt.)", "Tier 3 (Private)"]
tier_colors = ['#6366F1', '#8B5CF6', '#A78BFA']

# 6a. Placement by tier
tier_placement = df.groupby('College_Tier')['Is_Placed'].mean().reindex(tier_order)
bars = axes[0].bar(range(3), tier_placement.values * 100, color=tier_colors,
                   edgecolor='white', linewidth=0.5, width=0.6)
axes[0].set_xticks(range(3))
axes[0].set_xticklabels(['Tier 1\n(IIT/NIT)', 'Tier 2\n(State)', 'Tier 3\n(Private)'], fontsize=10)
for bar, val in zip(bars, tier_placement.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val*100:.1f}%', ha='center', fontsize=12, fontweight='bold', color='#E2E8F0')
axes[0].set_title('Placement Rate by Tier', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Placement Rate (%)')
axes[0].set_ylim(0, 100)
axes[0].grid(True, axis='y', alpha=0.2)

# 6b. Avg salary by tier
tier_salary = df[df['Is_Placed']==1].groupby('College_Tier')['Salary_LPA'].mean().reindex(tier_order)
bars = axes[1].bar(range(3), tier_salary.values, color=tier_colors,
                   edgecolor='white', linewidth=0.5, width=0.6)
axes[1].set_xticks(range(3))
axes[1].set_xticklabels(['Tier 1\n(IIT/NIT)', 'Tier 2\n(State)', 'Tier 3\n(Private)'], fontsize=10)
for bar, val in zip(bars, tier_salary.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f'₹{val:.1f}L', ha='center', fontsize=12, fontweight='bold', color='#E2E8F0')
axes[1].set_title('Avg Salary by Tier (Placed)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Salary (LPA)')
axes[1].grid(True, axis='y', alpha=0.2)

# 6c. CGPA distribution by tier
for tier, color in zip(tier_order, tier_colors):
    subset = df[df['College_Tier'] == tier]['CGPA']
    axes[2].hist(subset, bins=20, alpha=0.5, color=color, label=tier.split('(')[0].strip(),
                 edgecolor='white', linewidth=0.3)
axes[2].set_title('CGPA Distribution by Tier', fontsize=14, fontweight='bold')
axes[2].set_xlabel('CGPA')
axes[2].set_ylabel('Count')
axes[2].legend(frameon=True, facecolor='#1E293B', edgecolor='#334155', fontsize=9)
axes[2].grid(True, alpha=0.2)

fig.suptitle('College Tier Analysis', fontsize=18, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "06_college_tier_analysis")


# ── VIZ 7: Correlation Heatmap ──────────────────────────────────────────────
print("🎨 Generating Visualization 7: Correlation Heatmap...")
numeric_cols = ['CGPA', 'Backlogs', 'Python_Skill_Num', 'SQL_Skill_Num',
                'Excel_Skill_Num', 'Total_Skill_Score', 'Projects_Count',
                'Is_Placed', 'Salary_LPA']
corr_matrix = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='cool',
            center=0, ax=ax, linewidths=0.5, linecolor='#334155',
            annot_kws={'size': 10, 'fontweight': 'bold'},
            cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Heatmap — Key Variables', fontsize=16, fontweight='bold', pad=15)
labels = ['CGPA', 'Backlogs', 'Python', 'SQL', 'Excel', 'Skill Score',
          'Projects', 'Placed', 'Salary']
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.set_yticklabels(labels, rotation=0)
save_fig(fig, "07_correlation_heatmap")


# ── VIZ 8: Branch-wise Salary Box Plot ──────────────────────────────────────
print("🎨 Generating Visualization 8: Branch-wise Salary Distribution...")
branch_order = (df[df['Is_Placed']==1].groupby('Branch')['Salary_LPA']
                .median().sort_values(ascending=False).index.tolist())

fig, ax = plt.subplots(figsize=(14, 7))
sns.boxplot(data=df[df['Is_Placed']==1], x='Branch', y='Salary_LPA',
            order=branch_order, palette=PALETTE_BRANCH, ax=ax,
            width=0.6, fliersize=3,
            boxprops=dict(edgecolor='white', linewidth=0.5),
            medianprops=dict(color='#F59E0B', linewidth=2.5))
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha='right', fontsize=9)
ax.set_title('Salary Distribution by Branch (Placed Students)', fontsize=16, fontweight='bold', pad=15)
ax.set_ylabel('Salary (LPA)')
ax.set_xlabel('')
ax.grid(True, axis='y', alpha=0.2)
save_fig(fig, "08_branch_salary_boxplot")


# ── VIZ 9: Projects vs Placement ────────────────────────────────────────────
print("🎨 Generating Visualization 9: Projects vs Placement...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 9a. Placement rate by project count
proj_placement = df.groupby('Projects_Count')['Is_Placed'].mean()
axes[0].bar(proj_placement.index, proj_placement.values * 100,
            color=COLORS['primary'], edgecolor='white', linewidth=0.5, width=0.6)
for x, y in zip(proj_placement.index, proj_placement.values):
    axes[0].text(x, y*100 + 1.5, f'{y*100:.0f}%', ha='center', fontsize=10,
                 color='#E2E8F0', fontweight='bold')
axes[0].set_xlabel('Number of Projects')
axes[0].set_ylabel('Placement Rate (%)')
axes[0].set_title('Projects Count → Placement Rate', fontsize=14, fontweight='bold')
axes[0].set_ylim(0, 100)
axes[0].grid(True, axis='y', alpha=0.2)

# 9b. Avg salary by project count (placed)
proj_salary = df[df['Is_Placed']==1].groupby('Projects_Count')['Salary_LPA'].mean()
axes[1].bar(proj_salary.index, proj_salary.values,
            color=COLORS['secondary'], edgecolor='white', linewidth=0.5, width=0.6)
for x, y in zip(proj_salary.index, proj_salary.values):
    axes[1].text(x, y + 0.2, f'₹{y:.1f}L', ha='center', fontsize=10,
                 color='#E2E8F0', fontweight='bold')
axes[1].set_xlabel('Number of Projects')
axes[1].set_ylabel('Avg Salary (LPA)')
axes[1].set_title('Projects Count → Avg Salary', fontsize=14, fontweight='bold')
axes[1].grid(True, axis='y', alpha=0.2)

fig.suptitle('Impact of Projects on Outcomes', fontsize=18, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "09_projects_impact")


# ── VIZ 10: City Tier Analysis ──────────────────────────────────────────────
print("🎨 Generating Visualization 10: City Tier Analysis...")
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
city_tier_order = ['Tier 1', 'Tier 2', 'Tier 3']
city_colors = ['#EC4899', '#8B5CF6', '#06B6D4']

# 10a. Placement by city tier
ct_placement = df.groupby('City_Tier')['Is_Placed'].mean().reindex(city_tier_order)
bars = axes[0].bar(city_tier_order, ct_placement.values * 100, color=city_colors,
                   edgecolor='white', linewidth=0.5, width=0.5)
for bar, val in zip(bars, ct_placement.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val*100:.1f}%', ha='center', fontsize=13, fontweight='bold', color='#E2E8F0')
axes[0].set_title('Placement Rate by City Tier', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Placement Rate (%)')
axes[0].set_ylim(0, 100)
axes[0].grid(True, axis='y', alpha=0.2)

# 10b. Salary by city tier
ct_salary = df[df['Is_Placed']==1].groupby('City_Tier')['Salary_LPA'].mean().reindex(city_tier_order)
bars = axes[1].bar(city_tier_order, ct_salary.values, color=city_colors,
                   edgecolor='white', linewidth=0.5, width=0.5)
for bar, val in zip(bars, ct_salary.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f'₹{val:.1f}L', ha='center', fontsize=13, fontweight='bold', color='#E2E8F0')
axes[1].set_title('Avg Salary by City Tier', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Salary (LPA)')
axes[1].grid(True, axis='y', alpha=0.2)

fig.suptitle('City Tier Impact on Outcomes', fontsize=18, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "10_city_tier_analysis")


# ── VIZ 11: Gender Analysis ─────────────────────────────────────────────────
print("🎨 Generating Visualization 11: Gender Analysis...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
gender_colors = {'Male': '#6366F1', 'Female': '#EC4899'}

# 11a. Gender distribution
gender_counts = df['Gender'].value_counts()
axes[0].pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%',
            colors=[gender_colors[g] for g in gender_counts.index],
            startangle=90, textprops={'color': '#E2E8F0', 'fontsize': 12, 'fontweight': 'bold'},
            wedgeprops=dict(edgecolor='white', linewidth=1.5))
axes[0].set_title('Gender Distribution', fontsize=14, fontweight='bold')

# 11b. Placement by gender
gender_placement = df.groupby('Gender')['Is_Placed'].mean()
bars = axes[1].bar(gender_placement.index, gender_placement.values * 100,
                   color=[gender_colors[g] for g in gender_placement.index],
                   edgecolor='white', linewidth=0.5, width=0.45)
for bar, val in zip(bars, gender_placement.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val*100:.1f}%', ha='center', fontsize=13, fontweight='bold', color='#E2E8F0')
axes[1].set_title('Placement Rate', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Rate (%)')
axes[1].set_ylim(0, 100)
axes[1].grid(True, axis='y', alpha=0.2)

# 11c. Salary by gender
gender_salary = df[df['Is_Placed']==1].groupby('Gender')['Salary_LPA'].mean()
bars = axes[2].bar(gender_salary.index, gender_salary.values,
                   color=[gender_colors[g] for g in gender_salary.index],
                   edgecolor='white', linewidth=0.5, width=0.45)
for bar, val in zip(bars, gender_salary.values):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f'₹{val:.1f}L', ha='center', fontsize=13, fontweight='bold', color='#E2E8F0')
axes[2].set_title('Avg Salary (Placed)', fontsize=14, fontweight='bold')
axes[2].set_ylabel('Salary (LPA)')
axes[2].grid(True, axis='y', alpha=0.2)

fig.suptitle('Gender-based Analysis', fontsize=18, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "11_gender_analysis")


# ── VIZ 12: Backlogs Impact ─────────────────────────────────────────────────
print("🎨 Generating Visualization 12: Backlogs Impact...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 12a. Placement rate by backlogs
backlog_placement = df.groupby('Backlogs')['Is_Placed'].mean()
axes[0].bar(backlog_placement.index, backlog_placement.values * 100,
            color=COLORS['accent'], edgecolor='white', linewidth=0.5, width=0.6)
for x, y in zip(backlog_placement.index, backlog_placement.values):
    axes[0].text(x, y*100 + 1.5, f'{y*100:.0f}%', ha='center', fontsize=10,
                 color='#E2E8F0', fontweight='bold')
axes[0].set_xlabel('Number of Backlogs')
axes[0].set_ylabel('Placement Rate (%)')
axes[0].set_title('Backlogs → Placement Rate', fontsize=14, fontweight='bold')
axes[0].set_ylim(0, 100)
axes[0].grid(True, axis='y', alpha=0.2)

# 12b. CGPA vs Backlogs scatter
scatter = axes[1].scatter(df['Backlogs'], df['CGPA'],
                          c=df['Is_Placed'], cmap='RdYlGn', alpha=0.6,
                          s=40, edgecolors='white', linewidth=0.3)
axes[1].set_xlabel('Number of Backlogs')
axes[1].set_ylabel('CGPA')
axes[1].set_title('CGPA vs Backlogs (color=Placement)', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.2)
cbar = plt.colorbar(scatter, ax=axes[1], shrink=0.8, pad=0.02)
cbar.set_ticks([0.25, 0.75])
cbar.set_ticklabels(['Not Placed', 'Placed'])
cbar.ax.yaxis.set_tick_params(color='#94A3B8')
plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='#94A3B8')

fig.suptitle('Impact of Backlogs', fontsize=18, fontweight='bold', y=1.02)
fig.tight_layout()
save_fig(fig, "12_backlogs_impact")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3: KEY INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  🔍 KEY INSIGHTS & FINDINGS")
print("=" * 70)

overall_placement = df['Is_Placed'].mean() * 100
avg_salary_placed = df[df['Is_Placed']==1]['Salary_LPA'].mean()
median_salary = df[df['Is_Placed']==1]['Salary_LPA'].median()
cgpa_salary_corr = placed['CGPA'].corr(placed['Salary_LPA'])

print(f"""
  📊 OVERALL METRICS
  ├─ Total Students: {len(df)}
  ├─ Placement Rate: {overall_placement:.1f}%
  ├─ Avg Salary (Placed): ₹{avg_salary_placed:.2f} LPA
  ├─ Median Salary (Placed): ₹{median_salary:.2f} LPA
  └─ CGPA-Salary Correlation: {cgpa_salary_corr:.3f}

  🎓 CGPA IMPACT
  ├─ Placed students avg CGPA: {df[df['Is_Placed']==1]['CGPA'].mean():.2f}
  ├─ Not-placed avg CGPA: {df[df['Is_Placed']==0]['CGPA'].mean():.2f}
  └─ CGPA gap: {df[df['Is_Placed']==1]['CGPA'].mean() - df[df['Is_Placed']==0]['CGPA'].mean():.2f}

  🏢 TOP 3 BRANCHES (Placement Rate)""")

top_branches = df.groupby('Branch')['Is_Placed'].mean().sort_values(ascending=False).head(3)
for i, (branch, rate) in enumerate(top_branches.items(), 1):
    avg_sal = df[(df['Branch']==branch) & (df['Is_Placed']==1)]['Salary_LPA'].mean()
    print(f"  {'├' if i < 3 else '└'}─ {i}. {branch}: {rate*100:.1f}% placed, Avg ₹{avg_sal:.1f} LPA")

print(f"""
  💼 INTERNSHIP IMPACT
  ├─ With Internship: {df[df['Internship']=='Yes']['Is_Placed'].mean()*100:.1f}% placed
  ├─ Without Internship: {df[df['Internship']=='No']['Is_Placed'].mean()*100:.1f}% placed
  └─ Salary boost: ₹{df[(df['Internship']=='Yes')&(df['Is_Placed']==1)]['Salary_LPA'].mean() - df[(df['Internship']=='No')&(df['Is_Placed']==1)]['Salary_LPA'].mean():.2f} LPA

  🐍 PYTHON SKILL IMPACT
  ├─ Advanced: {df[df['Python_Skill']=='Advanced']['Is_Placed'].mean()*100:.1f}% placed
  ├─ Intermediate: {df[df['Python_Skill']=='Intermediate']['Is_Placed'].mean()*100:.1f}% placed
  └─ Beginner: {df[df['Python_Skill']=='Beginner']['Is_Placed'].mean()*100:.1f}% placed

  🏛️ COLLEGE TIER IMPACT""")

for tier in tier_order:
    rate = df[df['College_Tier']==tier]['Is_Placed'].mean() * 100
    sal = df[(df['College_Tier']==tier) & (df['Is_Placed']==1)]['Salary_LPA'].mean()
    symbol = '└' if tier == tier_order[-1] else '├'
    print(f"  {symbol}─ {tier}: {rate:.1f}% placed, Avg ₹{sal:.1f} LPA")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4: EXPORT CLEANED CSV FOR POWER BI
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  📤 EXPORTING CLEANED DATA FOR POWER BI")
print("=" * 70)

# Create Power BI optimized dataset
df_powerbi = df.copy()

# Add calculated fields useful for Power BI
df_powerbi['Placement_Binary'] = df_powerbi['Is_Placed']
df_powerbi['Has_Internship'] = (df_powerbi['Internship'] == 'Yes').astype(int)
df_powerbi['CGPA_Category'] = pd.cut(
    df_powerbi['CGPA'],
    bins=[0, 5, 6, 7, 8, 9, 10],
    labels=['< 5.0', '5.0-6.0', '6.0-7.0', '7.0-8.0', '8.0-9.0', '9.0-10.0']
)
df_powerbi['Salary_Range'] = df_powerbi['Salary_Category']
df_powerbi['Backlog_Category'] = pd.cut(
    df_powerbi['Backlogs'],
    bins=[-1, 0, 2, 10],
    labels=['No Backlogs', '1-2 Backlogs', '3+ Backlogs']
)

# Rename for Power BI readability
rename_map = {
    'Salary_LPA': 'Salary_Lakhs_Per_Annum',
    'Python_Skill_Num': 'Python_Score',
    'SQL_Skill_Num': 'SQL_Score',
    'Excel_Skill_Num': 'Excel_Score',
    'Total_Skill_Score': 'Total_Skills_Score',
}
df_powerbi.rename(columns=rename_map, inplace=True)

# Export
powerbi_path = os.path.join(DATA_DIR, "student_performance_powerbi.csv")
df_powerbi.to_csv(powerbi_path, index=False)
print(f"\n  ✅ Power BI CSV exported: {powerbi_path}")
print(f"  📊 Shape: {df_powerbi.shape}")
print(f"  📋 Columns: {list(df_powerbi.columns)}")

# Also export a clean version
clean_path = os.path.join(DATA_DIR, "student_performance_cleaned.csv")
df.to_csv(clean_path, index=False)
print(f"  ✅ Cleaned CSV exported: {clean_path}")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5: SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("  ✅ ANALYSIS COMPLETE — SUMMARY")
print("=" * 70)
print(f"""
  📁 Files Generated:
  ├─ Raw Dataset:     data/student_performance_raw.csv
  ├─ Cleaned Dataset: data/student_performance_cleaned.csv
  ├─ Power BI CSV:    data/student_performance_powerbi.csv
  └─ Visualizations:  visualizations/ (12 charts)

  📊 Visualizations Created:
  ├─ 01: CGPA Distribution by Placement
  ├─ 02: CGPA vs Salary Scatter + Correlation
  ├─ 03: Branch-wise Placement Rates
  ├─ 04: Skill Impact on Placement (Python/SQL/Excel)
  ├─ 05: Internship vs No Internship
  ├─ 06: College Tier Analysis
  ├─ 07: Correlation Heatmap
  ├─ 08: Branch-wise Salary Box Plots
  ├─ 09: Projects vs Outcomes
  ├─ 10: City Tier Analysis
  ├─ 11: Gender Analysis
  └─ 12: Backlogs Impact

  🏁 Ready for Power BI import!
""")
