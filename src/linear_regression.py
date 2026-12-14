from sklearn.linear_model import LinearRegression


def forecast(X,y,test):
    model = LinearRegression().fit(X.reshape(len(X),-1),y)
    return model.predict(test.reshape(len(test),-1))
