import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
def main():
    df= pd.read_csv("Final_Marks_Data.csv")
    df=df.drop_duplicates()
    #allow user to choose what subset they want to be visualized
    print("Choose a subset to see:")
    print("1: Daily Study Hours")
    print("2: Attendance (%)")
    print("3: Internal Test 1 Score")
    print("4: Internal Test 2 Score")
    print("5: Assignment Score(%)")
    choice=input("Choose subset of data to visualize with using the numbers: ")
    choice=choice.strip().lower()
    #make sure their choice is valid
    while choice not in ["1", "2", "3", "4", "5"]:
        print("Invalid input. Please try again!")
        choice=input("Choose subset of data to visualize with using the numbers: ")
        choice=choice.strip().lower()
    #based on choice, group data
    if choice=="1":
        groupings=[]
        for i in df.index:
            x=df.loc[i, "Daily Study Hours"]
            if x==0:
                groupings.append(int(0))
            elif x==1:
                groupings.append(int(1))
            elif x==2:
                groupings.append(int(2))
            elif x==3:
                groupings.append(int(3))
            elif x==4:
                groupings.append(int(4))
            elif x==5:
                groupings.append(int(5))
        # create new column
        df["group"]=groupings
        xLabel="Daily Study Hours"
    elif choice=="2":
        groupings=[]
        for i in df.index:
            x=df.loc[i, "Attendance (%)"]
            if 0<=x<=10:
                groupings.append("0-10")
            elif 10<x<=20:
                groupings.append("10-20")
            elif 20<x<=30:
                groupings.append("20-30")
            elif 30<x<=40:
                groupings.append("30-40")
            elif 40<x<=50:
                groupings.append("40-50")
            elif 50<x<=60:
                groupings.append("50-60")
            elif 60<x<=70:
                groupings.append("60-70")
            elif 70<x<=80:
                groupings.append("70-80")
            elif 80<x<=90:
                groupings.append("80-90")
            elif 90<x<=100:
                groupings.append("90-100")
        # create new column
        df["group"]=groupings
        xLabel="Attendance (%)"
    elif choice=="3":
        groupings=[]
        for i in df.index:
            x=df.loc[i, "Internal Test 1 (out of 40)"]
            if 0<=x<=10:
                groupings.append("0-10")
            elif 10<x<=20:
                groupings.append("10-20")
            elif 20<x<=30:
                groupings.append("20-30")
            elif 30<x<=40:
                groupings.append("30-40")
        df["group"]=groupings
        xLabel="Internal Test 1 (out of 40)"
    elif choice=="4":
        groupings=[]
        for i in df.index:
            x=df.loc[i, "Internal Test 2 (out of 40)"]
            if 0<=x<=10:
                groupings.append("0-10")
            elif 10<x<=20:
                groupings.append("10-20")
            elif 20<x<=30:
                groupings.append("20-30")
            elif 30<x<=40:
                groupings.append("30-40")
        # create new column
        df["group"]=groupings
        xLabel="Internal Test 2 (out of 40)"
    elif choice=="5":
        # create new column
        df["group"]=df["Assignment Score (out of 10)"].astype(int)
        xLabel="Assignment Score (out of 10)"


    #get mean final score for groups
    groupedData=df.groupby("group")["Final Exam Marks (out of 100)"].mean().sort_index()
    #create graph without machine learning
    fig1,ax1=plt.subplots(1,1, figsize=(14,8))
    fig1.suptitle("Grouping Average Final Exam Marks by " + xLabel)
    ax1.bar(groupedData.index, groupedData.values, color="blue")
    ax1.set_xlabel(xLabel)
    ax1.set_ylabel("Average Final Marks (out of 100)")
    fig1.tight_layout()
    fig1.savefig("withoutML.png")

    #graph 2 ml: using data user chooses to predict final exam score and compare to actual final exam score
    #select features
    X=df[["Attendance (%)", "Internal Test 1 (out of 40)", "Internal Test 2 (out of 40)", "Assignment Score (out of 10)", "Daily Study Hours"]]
    Y=df["Final Exam Marks (out of 100)"]
    #data divided into training and test
    X_train, X_test, y_train, y_test = train_test_split(X, Y,test_size=0.25, random_state=100)
    scaler = StandardScaler()
    scaler.fit(X_train)
    X_train = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    
    #train linear regression model
    model=LinearRegression()
    model.fit(X_train, y_train)
    #make prediction
    prediction=model.predict(X_test)

    #select variable for visualization
    if choice=="1":
        mlData=df.loc[y_test.index, "Daily Study Hours"]
    elif choice=="2":
        mlData=df.loc[y_test.index, "Attendance (%)"]
    elif choice=="3":
        mlData=df.loc[y_test.index, "Internal Test 1 (out of 40)"]
    elif choice=="4":
        mlData=df.loc[y_test.index, "Internal Test 2 (out of 40)"]
    elif choice=="5":
        mlData=df.loc[y_test.index, "Assignment Score (out of 10)"]
    #find actual and predicted per group
    data=mlData.unique()
    data=sorted(data)
    actualAvg=[]
    predictedAvg=[]
    for i in data:
        actualAvg.append(y_test[mlData==i].mean())
        predictedAvg.append(prediction[mlData==i].mean())

    #graph visualization for ML Graph
    fig2, ax2= plt.subplots(1,1,figsize=(14,8))
    fig2.suptitle("Average Predicted and Actual Final Exam Marks Based On " + xLabel)
    xValues= y_test.index
    ax2.plot(data, actualAvg ,color= "blue", alpha=0.5,  label="Average Actual Marks")
    ax2.plot(data, predictedAvg, color= "red", alpha=0.5, label= "Average Predicted Marks")
    ax2.set_xlabel(xLabel)
    ax2.legend()
    ax2.set_ylabel("Final Exam Marks (Out of 100)")
    fig2.tight_layout()
    fig2.savefig("withML.png")
if __name__ == '__main__':
    main()
