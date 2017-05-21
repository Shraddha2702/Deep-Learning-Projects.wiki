# Recurrent Neural Networks to predict Stock Prices

In RNN, the basic idea is to take into consideration what JUST Happened. Infact the errors are not being backpropogated but are being stored so that the RNNs don't perform the same error again.
Here different Libraries including scikit learn, keras, tensorflow and matplotlib are used.

Steps to be Performed : 
1) Data Preprocessing
2) Building the RNN
3) Fitting the Training set and testing
4) Prediction
5) Visualizing the Results 
6) Evaluating the RNN

### CODE SECTION

**Initializing the RNNs**   
`regressor = Sequential()`

**Adding the LSTM Layer and input layer**   
`regressor.add(LSTM(units = 4, activation = 'sigmoid', input_shape = (None,1)))   
regressor.add(Dense(units = 1))`

**Compile the Regressor, compile method used**   
`regressor.compile(optimizer = 'adam', loss = 'mean_squared_error')`

**Fitting the training set**   
`regressor.fit(X_train, y_train, batch_size = 32, epochs = 200)`

**Prediction**   
`test_set= pd.read_csv('Google_Stock_Price_Test.csv')   
real_stock_price = test_set.iloc[:,1:2].values`

**Getting the predicted Stock Prices of 2017**   
`inputs = real_stock_price`   
`inputs = sc.transform(inputs)`   
`inputs = np.reshape(inputs, (20,1,1))`   
`predicted_stock_price = regressor.predict(inputs)`   
`predicted_stock_price = sc.inverse_transform(predicted_stock_price)`


### OUTPUTS

**Prediction when Timestep = 1**   
![Timestep1](https://github.com/Shraddha2702/Deep-Learning-Projects/blob/master/Deep%20Learning%20A-Z/Volume%201%20-%20Supervised%20Deep%20Learning/Part%203%20-%20Recurrent%20Neural%20Networks%20(RNN)/Images/Prediction.png)

**Prediction when Timestep = 20**   
![Timestep20](https://github.com/Shraddha2702/Deep-Learning-Projects/blob/master/Deep%20Learning%20A-Z/Volume%201%20-%20Supervised%20Deep%20Learning/Part%203%20-%20Recurrent%20Neural%20Networks%20(RNN)/Images/rnn_20timesteps_1lstmlayers.png)

**Prediction when Timestep = 60**   
![Timestep60](https://github.com/Shraddha2702/Deep-Learning-Projects/blob/master/Deep%20Learning%20A-Z/Volume%201%20-%20Supervised%20Deep%20Learning/Part%203%20-%20Recurrent%20Neural%20Networks%20(RNN)/Images/rnn_60timesteps_1lstmlayers.png)