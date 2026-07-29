import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt

data=pd.read_csv('Data/WHO.csv')

def numerical_vs_numerical(col1,col2,col3,data,plot_type):
    plt.figure(figsize=(12, 6))
    if plot_type == 'scatterplot':
      sns.scatterplot(x=col1, y=col2,hue=col3,data=data)
      plt.title(f'scatter of {col1} vs {col2}')
      plt.show()
      corr = data[[col1, col2]].corr().iloc[0, 1]
      print(f'Correlation between {col1} and {col2}: {corr:.2f}')
    
    elif plot_type == 'lineplot':
      sns.lineplot(x=col1, y=col2, hue=col3, data=data)
      plt.title(f'lineplot of {col1} vs {col2}')
      plt.show()
    else:
      print('Invalid input')
    
def heatmap_correlation(col1,col2,data):
      sns.heatmap(data[[col1, col2]].corr(),annot=True)
      plt.title(f'heatmap of {col1} vs {col2}')
      plt.show()  

def numerical_vs_categorical(cat_col, num_col,data):
    sns.boxplot(x=cat_col, y=num_col, data=data)
    plt.xticks(rotation=90)
    plt.title(f'Box Plot of {num_col} by {cat_col}')
    plt.show()
def categorical_vs_categorical(cat_col1,cat_col2,data):
    crosstab = pd.crosstab(data[cat_col1], data[cat_col2])
    crosstab.plot(kind='bar', stacked=True)
    plt.title(f'Stacked Bar Plot of {cat_col1} vs {cat_col2}')
    plt.xticks(rotation=90)
    plt.show()


if __name__ == "__main__":
    print("Bivariate Analysis script loaded successfully.")
    print(data.head())