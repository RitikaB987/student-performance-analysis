# 📊 Student Performance & Career Outcomes in India

A comprehensive data analysis project examining the relationship between academic performance, skill proficiency, and career outcomes of 500 Indian college students.

## 🗂️ Project Structure

```
student_performance_analysis/
├── generate_dataset.py          # Generates realistic CSV dataset
├── eda_analysis.py              # Complete EDA with visualizations
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── data/
│   ├── student_performance_raw.csv       # Raw generated data
│   ├── student_performance_cleaned.csv   # Cleaned data
│   └── student_performance_powerbi.csv   # Power BI optimized export
└── visualizations/              # 12 publication-quality charts
    ├── 01_cgpa_distribution_placement.png
    ├── 02_cgpa_vs_salary_scatter.png
    ├── 03_branch_placement_rates.png
    ├── 04_skill_impact_placement.png
    ├── 05_internship_impact.png
    ├── 06_college_tier_analysis.png
    ├── 07_correlation_heatmap.png
    ├── 08_branch_salary_boxplot.png
    ├── 09_projects_impact.png
    ├── 10_city_tier_analysis.png
    ├── 11_gender_analysis.png
    └── 12_backlogs_impact.png
```

## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install pandas numpy matplotlib seaborn
```

### 2. Generate the Dataset
```bash
python generate_dataset.py
```
This creates a CSV with 500 student records containing: Student_ID, Gender, Age, City, College_Tier, Branch, CGPA, Backlogs, Python/SQL/Excel Skills, Internship, Projects_Count, Placement_Status, and Salary_LPA.

### 3. Run the EDA Analysis
```bash
python eda_analysis.py
```
This produces:
- 12 dark-themed premium visualizations in `visualizations/`
- Detailed console insights & statistics
- Cleaned CSV for further analysis
- Power BI-ready CSV with calculated fields

## 📊 Dataset Features

| Column | Description | Type |
|--------|------------|------|
| Student_ID | Unique identifier | String |
| Gender | Male / Female | Categorical |
| Age | Student age (21-24) | Numeric |
| City | Indian city | Categorical |
| City_Tier | Tier 1 / 2 / 3 | Categorical |
| College_Tier | IIT-NIT / State / Private | Categorical |
| Branch | Engineering branch | Categorical |
| CGPA | Grade point average (0-10) | Numeric |
| Backlogs | Number of backlogs | Numeric |
| Python_Skill | Beginner/Intermediate/Advanced | Ordinal |
| SQL_Skill | Beginner/Intermediate/Advanced | Ordinal |
| Excel_Skill | Beginner/Intermediate/Advanced | Ordinal |
| Internship | Yes / No | Binary |
| Projects_Count | Number of projects | Numeric |
| Placement_Status | Placed / Not Placed | Binary |
| Salary_LPA | Salary in Lakhs Per Annum | Numeric |

## 📈 Key Analyses Performed

1. **CGPA vs Salary Correlation** — Scatter plot with Pearson r coefficient
2. **Branch-wise Placement Rates** — Horizontal bar chart ranking all branches
3. **Skill Impact Analysis** — Python, SQL, Excel proficiency vs placement
4. **Internship Impact** — Placement rate & salary comparison
5. **College Tier Analysis** — Tier 1/2/3 placement & salary breakdown
6. **Correlation Heatmap** — All numeric variable relationships
7. **Projects Impact** — How project count affects outcomes
8. **City Tier Analysis** — Metro vs non-metro outcomes
9. **Gender Analysis** — Distribution, placement, and salary gaps
10. **Backlogs Impact** — Effect of academic backlogs on career

## 🔌 Power BI Integration

The exported `student_performance_powerbi.csv` includes pre-calculated fields:
- `CGPA_Category` — Bucketed CGPA ranges
- `Salary_Range` — Salary brackets
- `Backlog_Category` — Grouped backlogs
- `Python_Score`, `SQL_Score`, `Excel_Score` — Numeric skill scores (1-3)
- `Total_Skills_Score` — Aggregated skill score (3-9)
- `Placement_Binary` — 0/1 for DAX calculations

Import directly into Power BI Desktop and start building dashboards!

## 🛠️ Technologies Used

- **Python 3.x**
- **Pandas** — Data manipulation & analysis
- **NumPy** — Numerical computations
- **Matplotlib** — Core visualization engine
- **Seaborn** — Statistical visualizations
- **Power BI** — Dashboard creation (external)
