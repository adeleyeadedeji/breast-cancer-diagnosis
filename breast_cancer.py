# Importing the necessary libraries and modules
import os
import sys
from sklearn import svm, linear_model, neighbors, neural_network, naive_bayes, ensemble
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib
import seaborn as sns
from numpy import unique
from sklearn.mixture import GaussianMixture
import random


from matplotlib.figure import Figure

############ DESCRIPTIVE STATISTICS ################

# Read data from local disk. If data1.csv is not present, use the same
# Wisconsin Diagnostic Breast Cancer data that ships with scikit-learn.
def load_data(path="data1.csv"):
    if os.path.exists(path):
        return pd.read_csv(path)
    from sklearn.datasets import load_breast_cancer
    wdbc = load_breast_cancer(as_frame=True)
    df = wdbc.data.copy()
    renamed = {}
    for col in df.columns:
        parts = col.split(" ")
        if parts[0] in ("mean", "worst"):
            stat, name = parts[0], "_".join(parts[1:])
        else:
            stat, name = "se", "_".join(parts[:-1])
        renamed[col] = f"{name}_{stat}"
    df = df.rename(columns=renamed)
    df = df.rename(columns={"concave_points_se": "concave points_se"})
    df.insert(0, "diagnosis", np.where(wdbc.target == 0, "M", "B"))
    return df

data = load_data()


# Displaying descriptive statistics
print("=====================================================")
print("                                 DESCRIPTION        ")
print("=====================================================")
summary_stats = data.describe()
print(summary_stats)
summary_stats.to_csv("summary_stats.csv", index=True)


# Counting missing values in each column
missing_counts = data.isnull().sum()
print("\n\n=====================================================")
print("                                 MISSING VALUES        ")
print("=====================================================")
print(missing_counts)


# Create a table for diagnosis frequencies
diagnosis_table = pd.Series(data["diagnosis"]).value_counts()

# Create colors for the pie chart
colors = ["#1f77b4", "#ff7f0e"]

# Compute the proportion of each diagnosis category
diagnosis_prop_table = diagnosis_table / len(data) * 100

# Create labels for the pie chart
pielabels = [f"{diagnosis} - {proportion:.1f}%" for diagnosis,
             proportion in zip(diagnosis_prop_table.index, diagnosis_prop_table)]

# Create the pie chart
plt.pie(diagnosis_prop_table, labels=pielabels, colors=colors, autopct="%1.1f%%",
        startangle=90, wedgeprops={'linewidth': 1, 'edgecolor': 'gainsboro'})
plt.axis('equal')  # Equal aspect ratio ensures the pie chart is circular

# Add a title and legend
plt.title("Frequency of Cancer Diagnosis")
plt.legend(diagnosis_prop_table.index, loc="center left",
           bbox_to_anchor=(1, 0.5), title="Diagnosis", title_fontsize="medium")

# Show the plot
plt.show()


# Create a frequency distribution table DataFrame
frequency_table = pd.DataFrame({"Diagnosis": diagnosis_table.index,
                                "Frequency": diagnosis_table.values})

# Save the frequency distribution table to a .csv file
frequency_table.to_csv("frequency_distribution.csv", index=False)


# Calculate collinearity (correlation matrix)
corMatMy = data.iloc[:, 1:31].corr()

# Set up the figure
plt.figure(figsize=(12, 10))

# Create a custom diverging colormap
cmap = sns.color_palette("coolwarm", as_cmap=True)

# Plot the correlation matrix using seaborn's heatmap
sns.heatmap(corMatMy, annot=False, fmt=".2f", cmap=cmap, center=0,
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.7}, annot_kws={"size": 8})

# Customize the plot
plt.title("Correlation Matrix", fontsize=16)
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

# Show the plot
plt.show()

# Split the DataFrame into 'diagnosis' and 'features' parts
diagnosis = data.iloc[:, 0]
features = data.iloc[:, 1:]

# Get the unique values in the 'diagnosis' column (assuming 'B' and 'M' are the possible values)
unique_diagnosis = diagnosis.unique()

# Plot histograms for all feature columns
for column in features.columns:
    plt.figure()
    for diag in unique_diagnosis:
        plt.hist(features.loc[diagnosis == diag, column], alpha=0.5, label=diag)
    plt.xlabel(column)
    plt.ylabel('Frequency')
    plt.legend()
    plt.show()


# Split data into features and target variable
X = data.drop('diagnosis', axis=1)
y = data['diagnosis']

################ Scale the data###################
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#########Split data into training and testing sets ############
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Initializing the Models
svm_model = svm.SVC()
logistic_model = linear_model.LogisticRegression(random_state=42)
knn_model = neighbors.KNeighborsClassifier()
naive_bayes_model = naive_bayes.GaussianNB()
random_forest_model = RandomForestClassifier(random_state=42)


######################## Training the Models #################################

svm_model.fit(X_train, y_train)
logistic_model.fit(X_train, y_train)
knn_model.fit(X_train, y_train)
ann_model = MLPClassifier(max_iter=500, random_state=42)
ann_model.fit(X_train, y_train)
naive_bayes_model.fit(X_train, y_train)
random_forest_model.fit(X_train, y_train)


classifiers = [svm_model, logistic_model, knn_model, ann_model, naive_bayes_model, random_forest_model]
print("\n\n =======================================================================================\n")
print("        PERFORMANCE OF THE MODELS: CONFUSION MATRIX, ACCURACY, F1-SCORE AND PRECISION")
print("\n =======================================================================================\n")
i = 0
for classifier in classifiers:
    i +=1
    y_pred = classifier.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    acc = round(accuracy_score(y_test, y_pred),4)
    f1 = round(f1_score(y_test, y_pred, pos_label='M'),4)
    precision= round(precision_score(y_test, y_pred, pos_label='M'),4)

    print(f"\t ({i}) Classifier: {classifier.__class__.__name__}")
    print("\t \t Confusion Matrix:")
    print("\t \t \t " + str(cm[0][:]))
    print("\t \t \t " + str(cm[1][:]))
    print("\t \t Accuracy:", acc)
    print("\t \t F1 Score:", f1)
    print("\t \t Precision:", precision)
    print("\n")

##### Feature Importance Based on the Random Forest Model ####
rf_feature_importance = random_forest_model.feature_importances_

# create a table to display the feature importance
table = pd.DataFrame({'Feature': X.columns, 'Importance': rf_feature_importance})
table = table.sort_values('Importance', ascending=False)
print("\n\n =======================================================================================\n")
print("\t\t\t\t\t\t \t FEATURE IMPORTANCE")
print("\n =======================================================================================\n")

print(table)

print("\n\n\n =======================================================================================\n")
print("\t\t\t\t\t\t \t IGNORE THIS INCOMING WARNING")
print("\n =======================================================================================\n")

rf_feature_importance = random_forest_model.feature_importances_
ranks_and_features = zip(rf_feature_importance,X.columns)
ranks_and_features = sorted(ranks_and_features,reverse=True)
keys = [k[1] for k in ranks_and_features ] [::-1]
values = [k[0] for k in ranks_and_features ][::-1]
plt.figure(figsize=(12, 10))

plt.barh(keys, values)
plt.xlabel('Feature Importance')
plt.ylabel('Features')
#plt.title('Random Forest - Feature Importance')
plt.show()


## Top four classifiers based on their performance
print("\n\n =======================================================================================\n")
print("\t\t\t\t\t\t \t THE FOUR BEST MODELS")
print("\n =======================================================================================\n")

top_models = [('SVM', svm_model),('Logistic Regression', logistic_model), ('Naive Bayes', naive_bayes_model),
                   ('Artificial Neural Network', ann_model)]

for i in range(4):
    print("(" + str(i+1) + ")  " + str(top_models[i][0]) + " using the command " + str(top_models[i][1]))

##### Initialize the Ensemble Model #####
ensemble_model = ensemble.VotingClassifier(estimators=top_models,
                                           voting='hard')

# Training the ensemble model with the top four models
ensemble_model.fit(X_train, y_train)

# Testing the ensemble model
ensemble_pred = ensemble_model.predict(X_test)

#Evaluation of the Ensemble Model
cm_ensemble = confusion_matrix(y_test, ensemble_pred)
acc_ensemble = round(accuracy_score(y_test, ensemble_pred),4)
f1_ensemble = round(f1_score(y_test, ensemble_pred, pos_label='M'),4)
precision_ensemble= round(precision_score(y_test, ensemble_pred, pos_label='M'),4)

print("\n\n =======================================================================================\n")
print("\t\t\t\t\t\t \t PERFORMANCE OF THE ENSEMBLE MODEL")
print("\n =======================================================================================\n")

print("\t \t Confusion Matrix:")
print("\t \t \t " + str(cm_ensemble[0][:]))
print("\t \t \t " + str(cm_ensemble[1][:]))
print("\t \t Accuracy:", acc_ensemble)
print("\t \t F1 Score:", f1_ensemble)
print("\t \t Precision:", precision_ensemble)
print("\n")


# List of classifiers
classifiers = [
    ('SVM', svm_model),
    ('Logistic Regression', logistic_model),
    ('KNN', knn_model),
    ('ANN', ann_model),
    ('Naive Bayes', naive_bayes_model),
    ('Random Forest', random_forest_model)
]

# Lists to store performance metrics
accuracy_scores = []
f1_scores = []
precision_scores = []

# Create subplots for visualizing performance on an A4 size page
fig, axs = plt.subplots(len(classifiers), 2, figsize=(8.27, 11.69), constrained_layout=True)
plt.subplots_adjust(wspace=0.3, hspace=0.5)

for i, (classifier_name, classifier) in enumerate(classifiers):
    # Predictions
    y_pred = classifier.predict(X_test)

    # Performance metrics
    acc = round(accuracy_score(y_test, y_pred) * 100, 5)
    f1 = round(f1_score(y_test, y_pred, pos_label='M') * 100, 5)
    precision = round(precision_score(y_test, y_pred, pos_label='M') * 100, 5)

    # Store performance metrics
    accuracy_scores.append(acc)
    f1_scores.append(f1)
    precision_scores.append(precision)

    # Plot confusion matrix
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap='Blues', fmt='g', ax=axs[i, 0])
    axs[i, 0].set_title(f'{classifier_name} - Confusion Matrix')
    axs[i, 0].set_xlabel('Predicted')
    axs[i, 0].set_ylabel('Actual')

    # Plot bar chart for metrics
    metrics_names = ['Accuracy', 'F1 Score', 'Precision']
    metrics_values = [acc, f1, precision]
    axs[i, 1].bar(metrics_names, metrics_values, color=['lightblue', 'lightgreen', 'lightcoral'])
    axs[i, 1].set_title(f'{classifier_name} - Performance Metrics')
    axs[i, 1].set_ylabel('Score')

# Save the performance plots as an image
plt.savefig('classifier_performance.png', dpi=300, bbox_inches='tight')

# Show the plots
plt.show()

# Display a summary table of performance metrics
performance_summary = pd.DataFrame({
    'Classifier': [classifier_name for classifier_name, _ in classifiers],
    'Accuracy (%)': accuracy_scores,
    'F1 Score (%)': f1_scores,
    'Precision (%)': precision_scores
})

# Create a title for the table
title_text = 'Classifier Performance Summary'

# Display the summary table with larger size and adjusted font size
fig, ax = plt.subplots(figsize=(8.27, 2))
ax.axis('off')
table = ax.table(cellText=performance_summary.values, colLabels=performance_summary.columns, cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1, 1.5)

# Add a title separately
plt.title(title_text, fontsize=14)

# Save the summary table as an image
plt.savefig('classifier_performance_summary.png', dpi=300, bbox_inches='tight')

# Show the summary table
plt.show()

# Print the performance summary in tabular format
print("\nPERFORMANCE SUMMARY")
print(performance_summary)

#### Create a DataFrame to store the new dataset from Ensemble Predictions
# Convert the string in the Ensemble Prediction to float and save as cluster_list
cluster_list = []
for i in range(len(ensemble_pred)):
    if ensemble_pred[i] == 'M':
        cluster_list.append(0)
    elif ensemble_pred[i] =='B':
        cluster_list.append(1)

##### Create a new Dataset
new_dataset = pd.DataFrame(X_test, columns=X.columns)

# Add the predicted labels as a new column
new_dataset['predicted_diagnosis'] = cluster_list

#Remove existing .csv file so as to create space for the new .csv file
if os.path.exists("new_dataset3.csv"):
    os.remove("new_dataset3.csv") # one file at a time

# Save the new dataset to a CSV file
new_dataset.to_csv('new_dataset3.csv', index=False)

##### Applying unsupervised clustering on the ensemble predictions
cluster_data = []
cluster_data = pd.read_csv("new_dataset3.csv")
cluster_data.head()

features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
       'smoothness_mean', 'compactness_mean', 'concavity_mean',
       'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
       'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
       'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se',
       'fractal_dimension_se', 'radius_worst', 'texture_worst',
       'perimeter_worst', 'area_worst', 'smoothness_worst',
       'compactness_worst', 'concavity_worst', 'concave_points_worst',
       'symmetry_worst', 'fractal_dimension_worst']

data = cluster_data[features].copy()

data.head()

# define the model
n_components = 2
gaussian_model = GaussianMixture(n_components=n_components, random_state=42)

# train the model
gaussian_model.fit(data)

# assign each data point to a cluster
gaussian_result = gaussian_model.predict(data)

#### Evaluate the Gaussian Mixed Model on the Data #####
# Assess component weights and probabilities
weights = gaussian_model.weights_
probabilities = gaussian_model.predict_proba(data)

# Evaluate the model
bic = gaussian_model.bic(data)
aic = gaussian_model.aic(data)

# Plotting the data and estimated Gaussian components
x = np.linspace(-5, 10, 1000)
plt.figure(figsize=(10, 8))
plt.hist(data, bins=30, density=True, alpha=0.5, label='Data')
for i in range(n_components):
    mean = gaussian_model.means_[i][0]
    std = np.sqrt(gaussian_model.covariances_[i][0][0])
    plt.plot(x, weights[i] * np.exp(-(x - mean) ** 2 / (2 * std ** 2)) / np.sqrt(2 * np.pi * std ** 2),
             label=f'Component {i+1}')
plt.legend()
plt.xlabel('Value')
plt.ylabel('Density')
#plt.title('GMM Fit to the Data')
plt.xlim(-3, 4.5)  # Set x-axis limits from 0 to 6
plt.ylim(0, 1.0) #Set y-axis limits from 0 to 6

plt.show()

print("\n\n =======================================================================================\n")
print("\t\t\t\t\t\t \t GAUSSIAN MODEL: WEIGHTS AND PROBABILITIES")
print("\n =======================================================================================\n")


# Print the results
print(f"\t \t Component 1 Weight = {round(weights[0],4)}\t \t  Component 2 Weight = {round(weights[1],4)}" )
print("\t \t Probabilities:")
for i in range(n_components):
    print(f"\t \t Component {i+1}: {probabilities[:3, i]}")
print("\n\t \t BIC:", bic)
print("\t \t AIC:", aic)

# get all of the unique clusters
gaussian_clusters = unique(gaussian_result)

# GMM cluster numbers are arbitrary, so link each cluster to the diagnosis
# (0 = Malignant, 1 = Benign) that the ensemble predicted most often in it.
cluster_to_diagnosis = {}
for c in gaussian_clusters:
    labels_in_cluster = cluster_data.loc[gaussian_result == c, "predicted_diagnosis"]
    cluster_to_diagnosis[c] = int(labels_in_cluster.mode()[0])

predicted_diagnosis = cluster_data.predicted_diagnosis

# Create an empty list to store cluster dataframes
clusters = []

# Iterate over each cluster
print("\n\n =======================================================================================\n")
print("\t\t\t\t\t\t \t CLUSTERS")
print("\n =======================================================================================\n")
for i in gaussian_clusters:
    # Filter the cluster data based on predicted diagnosis and features
    cluster = cluster_data[predicted_diagnosis == i][["predicted_diagnosis"] + features]
    clusters.append(cluster)

    # Print cluster information
    count = cluster['predicted_diagnosis'].value_counts()
    percentage = cluster['predicted_diagnosis'].value_counts(normalize=True) * 100
    print(f"\t \t \t \t CLUSTER {i}")
    print("\t \t \t \t \t \t Count: ",count.to_string(header=False))
    print("\t \t \t \t \t Percentage:", percentage.to_string(header=False))
    print("\n")

# Calculate average features for each cluster
average_features = []
for i, cluster in enumerate(clusters):
    average = cluster[features].mean()
    average_features.append(average)
    average_df = pd.DataFrame(average_features, columns=features)
    #print (average_df)

# Create a scatter plot for cluster 0 and 1
plt.scatter(range(len(average_df.columns)), average_df.iloc[0], color='red', marker='o', label="Cluster 0")
plt.scatter(range(len(average_df.columns)), average_df.iloc[1], color='green', marker='o', label="Cluster 1")

# Add legend, labels, and title to the plot
plt.legend()
plt.xlabel("Features")
plt.ylabel("Average Feature Value")
#plt.title("Cluster Plot")

plt.show()

# AI implementation

# Save the Clustering Model
joblib.dump(gaussian_model, 'gaussian_clustering.joblib')


# Load the trained clustering model
model = joblib.load('gaussian_clustering.joblib')

# Function to perform cancer diagnosis prediction
def predict_diagnosis(data):
    # Perform clustering on the input data
    cluster_label = cluster_to_diagnosis[model.predict(data)[0]]

    # Map the cluster label to a diagnosis (Malignant or Benign)
    if cluster_label == 0:
        diagnosis = "Malignant"
    else:
        diagnosis = "Benign"

    # Return the predicted diagnosis
    return diagnosis

# Function to handle button click event
def predict_button_click():
    # Get input values from entry fields
    input_values = [float(entry.get()) for entry in entry_fields.values()]

    # Create a DataFrame from the input values
    input_data = pd.DataFrame([input_values], columns=entry_fields.keys())

    # Perform prediction using the trained clustering model
    result = predict_diagnosis(input_data)
    if result == "Malignant":
        cluster_label = 0
    else:
        cluster_label = 1

    print("\n",result, cluster_label,"\n")

    # Similarity between the new data and the average of its cluster (correlation)
    data_list = average_df.values.tolist()
    input_data_list = input_data.values.tolist()
    percent_output = round(100-abs(100*np.corrcoef(input_data_list, data_list[cluster_label])[0, 1]),2)

    b = max(input_data_list[0])
    a = min(input_data_list[0])
    scale_factor = b-a
    input_data_list = [(y - a)/(scale_factor) for y in input_data_list[0]]
    b = max(data_list[cluster_label])
    a = min(data_list[cluster_label])
    scale_factor = b-a
    data_list = [(y-a)/(scale_factor) for y in data_list[cluster_label] ]

    result_window = tk.Toplevel()
    result_window.title("Classification")
    result_window.resizable(True, True)


    # Create a Figure for the Matplotlib plot
    fig = Figure(figsize=(6, 6))
    ax = fig.add_subplot(111)
    ax.scatter(range(len(data_list)), data_list, marker='*', color='red', label=result)
    ax.scatter(range(len(input_data_list)), input_data_list, marker='o', color='blue', label='New')
    ax.set_xlabel("Features")
    ax.set_ylabel(result + " Cluster and New Data")
    ax.legend(loc='upper left', bbox_to_anchor=(0.5, 1.13))

    # Create a Tkinter PhotoImage from the Matplotlib figure
    canvas = tkagg.FigureCanvasTkAgg(fig, master=result_window)
    canvas_widget = canvas.get_tk_widget()

    # Use pack to expand the canvas as the window is resized
    canvas_widget.pack(fill=tk.BOTH, expand=True)


    #Display the classified and percentages on the window
    result_label = tk.Label(result_window, text =  f"Cancer classification:  {percent_output}%  {result}", font=("Arial", 14))
    result_label.pack(pady=10)



# Run with --no-gui to skip the desktop interface (for example on a server)
if "--no-gui" in sys.argv:
    sys.exit(0)

# Desktop interface (needs tkinter)
import tkinter as tk
import matplotlib.backends.backend_tkagg as tkagg
from PIL import Image, ImageTk

# Create the application window
window = tk.Tk()
window.title("Breast Cancer Diagnosis System")
window.geometry("1200x1200")
window.resizable(True, True)

# Create a canvas to place the background image
canvas = tk.Canvas(window, width=900, height=900)
canvas.pack()

# Load the background image, if it is available
if os.path.exists("img_cancer.jpg"):
    bg_image = Image.open("img_cancer.jpg")
    bg_photo = ImageTk.PhotoImage(bg_image)
    canvas.create_image(0.5, 0.5, anchor=tk.NW, image=bg_photo)


# Create a frame for the input fields
input_frame = tk.Frame(window, bg='white')
input_frame.place(relx=0.5, rely=0.5, anchor=tk.CENTER)


# Create the input labels and entry fields
labels = [
            'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
            'smoothness_mean', 'compactness_mean', 'concavity_mean',
           'concave_points_mean', 'symmetry_mean', 'fractal_dimension_mean',
           'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
           'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se',
           'fractal_dimension_se', 'radius_worst', 'texture_worst',
           'perimeter_worst', 'area_worst', 'smoothness_worst',
           'compactness_worst', 'concavity_worst', 'concave_points_worst',
           'symmetry_worst', 'fractal_dimension_worst'
]

num_labels = len(labels)
num_columns = 3
rows_per_column = num_labels // num_columns + 1

# Create a dictionary to hold the entry fields
entry_fields = {}

default_values = {}
for i, label_text in enumerate(labels):

    label = tk.Label(input_frame, text=label_text + ":", font=("Arial", 10))
    label.grid(column=i % num_columns * 2, row=i // num_columns, sticky="e", pady=20)

    default_value = default_values.get(label_text,round(random.uniform(-5,5),2))
    entry = tk.Entry(input_frame, font=("Arial", 11))
    entry.insert(tk.END, default_value)
    entry.grid(column=i % num_columns * 2 + 1, row=i // num_columns, pady=20)

    # Store the entry field in the dictionary
    entry_fields[label_text] = entry


text_label = tk.Label(window, text="BREAST CANCER DIAGNOSIS SYSTEM",
                      bg="#D3D3D3", fg="black", font=("Arial", 16), padx=10, pady=10)
text_label.place(relx=0.5, rely=0.06, anchor=tk.CENTER)

# Create the predict button
predict_button = tk.Button(window, text="Submit", command=predict_button_click,
                           bg="#4caf50", fg="white", font=("Arial", 12), padx=10, pady=10)
predict_button.place(relx=0.5, rely=0.95, anchor=tk.CENTER)


# Run the application
window.mainloop()
