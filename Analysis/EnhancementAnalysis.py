import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data=pd.read_csv('Data/WHO.csv')

# إعداد الشكل الجمالي
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.facecolor'] = '#f8f9fa'
plt.rcParams['axes.facecolor'] = '#f8f9fa'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.labelsize'] = 14

def print_motivation(text):
    print(f"\033[1m\033[94mMOTIVATION:\033[0m {text}")

def print_finding(text):
    print(f"\033[1m\033[92mFINDING:\033[0m {text}")

# 1️⃣ توزيع العمر المتوقع
def plot_life_expectancy_distribution(data):
    print_motivation("Understanding global health by visualizing life expectancy distribution.")
    plt.figure(figsize=(12,7))
    sns.histplot(data['LifeExpectancy'], kde=True, color='teal', alpha=0.6)
    plt.title("Life Expectancy Distribution", pad=20)
    plt.xlabel("Life Expectancy (Years)", labelpad=15)
    plt.ylabel("Frequency", labelpad=15)
    sns.despine()
    plt.show()
    print_finding("Most countries cluster between 60–80 years, highlighting disparities in healthcare access.")

# 2️⃣ العلاقة بين التعليم والعمر المتوقع
def plot_literacy_vs_life(data):
    print_motivation("Exploring how literacy impacts health outcomes.")
    plt.figure(figsize=(12,7))
    sns.scatterplot(data=data, x='LiteracyRate', y='LifeExpectancy', hue='Region', alpha=0.7, palette='Set2')
    plt.title("Literacy Rate vs Life Expectancy", pad=20)
    plt.xlabel("Literacy Rate (%)", labelpad=15)
    plt.ylabel("Life Expectancy (Years)", labelpad=15)
    sns.despine()
    plt.show()
    print_finding("Countries with higher literacy rates generally enjoy longer life expectancy.")

# 3️⃣ العلاقة بين الدخل القومي والعمر المتوقع
def plot_gni_vs_life(data):
    print_motivation("Analyzing economic prosperity as a driver of health outcomes.")
    plt.figure(figsize=(12,7))
    sns.scatterplot(data=data, x='GNI', y='LifeExpectancy', hue='Region', alpha=0.7, palette='coolwarm')
    plt.title("GNI vs Life Expectancy", pad=20)
    plt.xlabel("Gross National Income per capita", labelpad=15)
    plt.ylabel("Life Expectancy (Years)", labelpad=15)
    sns.despine()
    plt.show()
    print_finding("Higher GNI strongly correlates with longer life expectancy, reflecting better healthcare and living standards.")

# 4️⃣ معدل الخصوبة مقابل وفيات الأطفال
def plot_fertility_vs_child_mortality(data):
    print_motivation("Investigating how fertility rates relate to child mortality.")
    plt.figure(figsize=(12,7))
    sns.scatterplot(data=data, x='FertilityRate', y='ChildMortality', hue='Region', alpha=0.7, palette='magma')
    plt.title("Fertility Rate vs Child Mortality", pad=20)
    plt.xlabel("Fertility Rate (Children per Woman)", labelpad=15)
    plt.ylabel("Child Mortality (per 1000 live births)", labelpad=15)
    sns.despine()
    plt.show()
    print_finding("Higher fertility rates often coincide with higher child mortality, especially in low-income regions.")

# 5️⃣ المشتركين في الهواتف المحمولة مقابل العمر المتوقع
def plot_cellular_vs_life(data):
    print_motivation("Checking if technology penetration aligns with better health outcomes.")
    plt.figure(figsize=(12,7))
    sns.scatterplot(data=data, x='CellularSubscribers', y='LifeExpectancy', hue='Region', alpha=0.7, palette='Spectral')
    plt.title("Cellular Subscribers vs Life Expectancy", pad=20)
    plt.xlabel("Cellular Subscribers (per 100 people)", labelpad=15)
    plt.ylabel("Life Expectancy (Years)", labelpad=15)
    sns.despine()
    plt.show()
    print_finding("Countries with higher mobile penetration often show better life expectancy, reflecting stronger infrastructure.")

if __name__ == "__main__":
    print("WHO Dataset Visualization module ready.")
