"""
==============================================================================
 Student Performance & Career Outcomes in India — Dataset Generator
 Generates a realistic CSV of 500 Indian college students
==============================================================================
"""

import pandas as pd
import numpy as np
import random
import os

# Seed for reproducibility
np.random.seed(42)
random.seed(42)

N = 500  # Number of students

# ── 1. Branches & their realistic distribution weights ──────────────────────
branches = [
    "Computer Science", "Information Technology", "Electronics & Comm.",
    "Electrical Engineering", "Mechanical Engineering", "Civil Engineering",
    "Chemical Engineering", "Biotechnology", "Data Science", "AI & ML"
]
branch_weights = [0.18, 0.10, 0.12, 0.08, 0.14, 0.10, 0.06, 0.05, 0.09, 0.08]

# ── 2. Indian cities with tier classification ───────────────────────────────
cities_tier1 = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune", "Kolkata"]
cities_tier2 = ["Jaipur", "Lucknow", "Chandigarh", "Nagpur", "Indore", "Bhopal",
                "Ahmedabad", "Kochi", "Coimbatore", "Visakhapatnam"]
cities_tier3 = ["Patna", "Ranchi", "Dehradun", "Raipur", "Guwahati", "Thiruvananthapuram",
                "Mangalore", "Mysuru", "Jalandhar", "Varanasi"]

all_cities = cities_tier1 + cities_tier2 + cities_tier3
city_weights = ([0.06] * len(cities_tier1) +
                [0.035] * len(cities_tier2) +
                [0.021] * len(cities_tier3))
# Normalize
city_weights = [w / sum(city_weights) for w in city_weights]


# ── 3. College tiers ────────────────────────────────────────────────────────
college_tiers = ["Tier 1 (IIT/NIT/IIIT)", "Tier 2 (State Govt.)", "Tier 3 (Private)"]
college_tier_weights = [0.15, 0.35, 0.50]


def get_city_tier(city):
    if city in cities_tier1:
        return "Tier 1"
    elif city in cities_tier2:
        return "Tier 2"
    return "Tier 3"


def generate_cgpa(college_tier):
    """Generate CGPA based on college tier — better colleges skew higher."""
    if college_tier == "Tier 1 (IIT/NIT/IIIT)":
        return round(np.clip(np.random.normal(7.8, 0.9), 5.0, 10.0), 2)
    elif college_tier == "Tier 2 (State Govt.)":
        return round(np.clip(np.random.normal(7.0, 1.1), 4.5, 10.0), 2)
    else:
        return round(np.clip(np.random.normal(6.5, 1.3), 4.0, 10.0), 2)


def generate_backlogs(cgpa):
    """Lower CGPA → higher chance of backlogs."""
    if cgpa >= 8.0:
        return np.random.choice([0, 0, 0, 0, 0, 1], p=[0.17, 0.17, 0.17, 0.17, 0.17, 0.15])
    elif cgpa >= 6.5:
        return np.random.choice([0, 1, 2, 3], p=[0.50, 0.30, 0.15, 0.05])
    elif cgpa >= 5.0:
        return np.random.choice([0, 1, 2, 3, 4, 5], p=[0.20, 0.25, 0.25, 0.15, 0.10, 0.05])
    else:
        return np.random.choice([1, 2, 3, 4, 5, 6, 7], p=[0.10, 0.15, 0.20, 0.20, 0.15, 0.10, 0.10])


def generate_skills(branch):
    """Skill proficiency based on branch relevance."""
    tech_branches = ["Computer Science", "Information Technology", "Data Science", "AI & ML"]

    if branch in tech_branches:
        python_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                        p=[0.10, 0.35, 0.55])
        sql_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                     p=[0.15, 0.40, 0.45])
        excel_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                       p=[0.25, 0.45, 0.30])
    elif branch in ["Electronics & Comm.", "Electrical Engineering"]:
        python_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                        p=[0.30, 0.45, 0.25])
        sql_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                     p=[0.35, 0.40, 0.25])
        excel_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                       p=[0.20, 0.45, 0.35])
    else:
        python_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                        p=[0.50, 0.35, 0.15])
        sql_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                     p=[0.45, 0.35, 0.20])
        excel_skill = np.random.choice(["Beginner", "Intermediate", "Advanced"],
                                       p=[0.20, 0.40, 0.40])
    return python_skill, sql_skill, excel_skill


def generate_internship(cgpa, college_tier, branch):
    """Internship probability depends on CGPA, college tier & branch."""
    base_prob = 0.3
    if cgpa >= 8.0:
        base_prob += 0.25
    elif cgpa >= 7.0:
        base_prob += 0.15

    if college_tier == "Tier 1 (IIT/NIT/IIIT)":
        base_prob += 0.20
    elif college_tier == "Tier 2 (State Govt.)":
        base_prob += 0.08

    if branch in ["Computer Science", "Data Science", "AI & ML", "Information Technology"]:
        base_prob += 0.10

    return "Yes" if random.random() < min(base_prob, 0.95) else "No"


def generate_projects(cgpa, branch, internship):
    """Project count based on academic profile."""
    base = 1
    if cgpa >= 8.0:
        base += np.random.choice([1, 2, 3], p=[0.3, 0.4, 0.3])
    elif cgpa >= 6.5:
        base += np.random.choice([0, 1, 2], p=[0.3, 0.4, 0.3])

    if branch in ["Computer Science", "Data Science", "AI & ML", "Information Technology"]:
        base += np.random.choice([0, 1, 2], p=[0.2, 0.5, 0.3])

    if internship == "Yes":
        base += np.random.choice([0, 1], p=[0.4, 0.6])

    return min(base, 8)


def generate_placement(cgpa, backlogs, internship, python_skill, projects, college_tier, branch):
    """Realistic placement probability based on multiple factors."""
    score = 0.0

    # CGPA impact
    if cgpa >= 8.5:
        score += 0.30
    elif cgpa >= 7.5:
        score += 0.20
    elif cgpa >= 6.5:
        score += 0.10
    else:
        score -= 0.10

    # Backlogs penalty
    score -= backlogs * 0.08

    # Internship boost
    if internship == "Yes":
        score += 0.18

    # Skills boost
    if python_skill == "Advanced":
        score += 0.12
    elif python_skill == "Intermediate":
        score += 0.05

    # Projects boost
    score += min(projects * 0.04, 0.16)

    # College tier impact
    if college_tier == "Tier 1 (IIT/NIT/IIIT)":
        score += 0.22
    elif college_tier == "Tier 2 (State Govt.)":
        score += 0.08

    # Branch impact
    high_demand = ["Computer Science", "Data Science", "AI & ML", "Information Technology"]
    if branch in high_demand:
        score += 0.10

    placement_prob = np.clip(0.40 + score, 0.05, 0.95)
    return "Placed" if random.random() < placement_prob else "Not Placed"


def generate_salary(placement, cgpa, college_tier, branch, internship, python_skill, city):
    """Generate realistic salary in LPA (Lakhs Per Annum) for placed students."""
    if placement == "Not Placed":
        return 0.0

    # Base salary by college tier (in LPA)
    if college_tier == "Tier 1 (IIT/NIT/IIIT)":
        base = np.random.normal(12.0, 4.0)
    elif college_tier == "Tier 2 (State Govt.)":
        base = np.random.normal(6.0, 2.5)
    else:
        base = np.random.normal(4.0, 1.8)

    # CGPA multiplier
    if cgpa >= 9.0:
        base *= 1.30
    elif cgpa >= 8.0:
        base *= 1.15
    elif cgpa >= 7.0:
        base *= 1.05

    # Branch multiplier
    if branch in ["Computer Science", "Data Science", "AI & ML"]:
        base *= 1.20
    elif branch in ["Information Technology", "Electronics & Comm."]:
        base *= 1.08

    # Internship bonus
    if internship == "Yes":
        base *= 1.10

    # Skill bonus
    if python_skill == "Advanced":
        base *= 1.08

    # City cost-of-living adjustment
    city_tier = get_city_tier(city)
    if city_tier == "Tier 1":
        base *= 1.10
    elif city_tier == "Tier 3":
        base *= 0.90

    # Clamp to realistic Indian salary range
    salary = round(np.clip(base, 2.0, 45.0), 2)
    return salary


def generate_gender():
    """Realistic gender distribution in Indian engineering colleges."""
    return np.random.choice(["Male", "Female"], p=[0.65, 0.35])


def generate_age():
    """Age distribution for final-year students."""
    return np.random.choice([21, 22, 23, 24], p=[0.30, 0.40, 0.20, 0.10])


# ── Generate the dataset ────────────────────────────────────────────────────
print("🔄 Generating dataset of 500 Indian college students...")

data = []
for i in range(N):
    student_id = f"STU{i+1:04d}"
    branch = random.choices(branches, weights=branch_weights, k=1)[0]
    city = random.choices(all_cities, weights=city_weights, k=1)[0]
    college_tier = random.choices(college_tiers, weights=college_tier_weights, k=1)[0]
    gender = generate_gender()
    age = generate_age()
    cgpa = generate_cgpa(college_tier)
    backlogs = generate_backlogs(cgpa)
    python_skill, sql_skill, excel_skill = generate_skills(branch)
    internship = generate_internship(cgpa, college_tier, branch)
    projects = generate_projects(cgpa, branch, internship)
    placement = generate_placement(cgpa, backlogs, internship, python_skill,
                                   projects, college_tier, branch)
    salary = generate_salary(placement, cgpa, college_tier, branch,
                             internship, python_skill, city)

    data.append({
        "Student_ID": student_id,
        "Gender": gender,
        "Age": age,
        "City": city,
        "City_Tier": get_city_tier(city),
        "College_Tier": college_tier,
        "Branch": branch,
        "CGPA": cgpa,
        "Backlogs": backlogs,
        "Python_Skill": python_skill,
        "SQL_Skill": sql_skill,
        "Excel_Skill": excel_skill,
        "Internship": internship,
        "Projects_Count": projects,
        "Placement_Status": placement,
        "Salary_LPA": salary
    })

df = pd.DataFrame(data)

# ── Save raw dataset ────────────────────────────────────────────────────────
output_dir = os.path.dirname(os.path.abspath(__file__))
raw_path = os.path.join(output_dir, "data", "student_performance_raw.csv")
os.makedirs(os.path.dirname(raw_path), exist_ok=True)
df.to_csv(raw_path, index=False)

print(f"✅ Dataset generated: {raw_path}")
print(f"📊 Shape: {df.shape}")
print(f"\n📋 Column Summary:")
print(df.describe(include='all').to_string())
print(f"\n🎯 Placement Rate: {(df['Placement_Status'] == 'Placed').mean()*100:.1f}%")
print(f"💰 Avg Salary (Placed): ₹{df[df['Salary_LPA'] > 0]['Salary_LPA'].mean():.2f} LPA")
print(f"📚 Branch Distribution:\n{df['Branch'].value_counts().to_string()}")
