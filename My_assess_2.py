import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


print("STEP 1------>")
file_name = ('SectionB-Q2-Adobe_Data.csv')
df = pd.read_csv(file_name)

print("Data loaded")
print(df.head())

df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

print("Data sorted by date")

values = df[['Open', 'High', 'Low', 'Close', 'Volume']].values
print("Total rows:", len(values))


print("\nSTEP 2------>")

split = int(len(values) * 0.8)

train_data = values[:split]
test_data = values[split:]

print("Training rows:", len(train_data))
print("Testing rows:", len(test_data))


print("\nSTEP 3------>")

scaler = MinMaxScaler()

train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)

print("Scaling completed")


print("\nSTEP 4------>")

lookback = 60

X_train = []
y_train = []

for i in range(lookback, len(train_scaled)):
    X_train.append(train_scaled[i-60:i])
    y_train.append(train_scaled[i, 3])   

X_train = np.array(X_train)
y_train = np.array(y_train)

X_test = []
y_test = []

for i in range(lookback, len(test_scaled)):
    X_test.append(test_scaled[i-60:i])
    y_test.append(test_scaled[i, 3])

X_test = np.array(X_test)
y_test = np.array(y_test)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)


print("\nSTEP 5------>")

rnn_model = Sequential()
rnn_model.add(SimpleRNN(50, return_sequences=True,
                        input_shape=(X_train.shape[1], X_train.shape[2])))
rnn_model.add(Dropout(0.2))
rnn_model.add(SimpleRNN(50))
rnn_model.add(Dropout(0.2))
rnn_model.add(Dense(1))

rnn_model.compile(optimizer='adam', loss='mean_squared_error')

stop = EarlyStopping(monitor='val_loss', patience=5)

print("Training RNN...")
rnn_model.fit(X_train, y_train, epochs=15, batch_size=32,
              validation_data=(X_test, y_test), callbacks=[stop])

rnn_pred = rnn_model.predict(X_test)


print("\nSTEP 6------>")

lstm_model = Sequential()
lstm_model.add(LSTM(50, return_sequences=True,
                    input_shape=(X_train.shape[1], X_train.shape[2])))
lstm_model.add(Dropout(0.2))
lstm_model.add(LSTM(50))
lstm_model.add(Dropout(0.2))
lstm_model.add(Dense(1))

lstm_model.compile(optimizer='adam', loss='mean_squared_error')

print("Training LSTM...")
lstm_model.fit(X_train, y_train, epochs=15, batch_size=32,
               validation_data=(X_test, y_test), callbacks=[stop])

lstm_pred = lstm_model.predict(X_test)


print("\nSTEP 7------>")

gru_model = Sequential()
gru_model.add(GRU(50, return_sequences=True,
                  input_shape=(X_train.shape[1], X_train.shape[2])))
gru_model.add(Dropout(0.2))
gru_model.add(GRU(50))
gru_model.add(Dropout(0.2))
gru_model.add(Dense(1))

gru_model.compile(optimizer='adam', loss='mean_squared_error')

print("Training GRU...")
gru_model.fit(X_train, y_train, epochs=15, batch_size=32,
              validation_data=(X_test, y_test), callbacks=[stop])

gru_pred = gru_model.predict(X_test)


print("\nSTEP 8------>")

def back_to_price(pred):
    temp = np.zeros((len(pred), 5))
    temp[:, 3] = pred.flatten()
    return scaler.inverse_transform(temp)[:, 3]

real_prices = back_to_price(y_test)
rnn_prices = back_to_price(rnn_pred)
lstm_prices = back_to_price(lstm_pred)
gru_prices = back_to_price(gru_pred)


print("\nSTEP 9------>")

rnn_rmse = np.sqrt(mean_squared_error(real_prices, rnn_prices))
lstm_rmse = np.sqrt(mean_squared_error(real_prices, lstm_prices))
gru_rmse = np.sqrt(mean_squared_error(real_prices, gru_prices))

print("RNN RMSE :", rnn_rmse)
print("LSTM RMSE:", lstm_rmse)
print("GRU RMSE :", gru_rmse)


print("\nSTEP 10------>")

plt.figure(figsize=(12,6))

plt.plot(real_prices, label='Actual Price', color='blue')
plt.plot(lstm_prices, label='LSTM Prediction', color='red')
plt.plot(gru_prices, label='GRU Prediction', color='green')

plt.title('Adobe Stock Price Prediction')
plt.xlabel('Days')
plt.ylabel('Price')
plt.legend()
plt.grid(True)

plt.savefig('adobe_stock_prediction_simple.png')
plt.show()


print("\nCODE FINISHED")
print("MISSION PASSED")