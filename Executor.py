from datetime import datetime
import joblib
import pandas as pd
import numpy as np
import serial
import time
import requests

ser = serial.Serial('COM4', 115200, timeout=1)
time.sleep(2)

# 載入已訓練的模型
stage1_WQImodel = joblib.load('stage1_WQImodel2.joblib')
stage2_WQImodel = joblib.load('stage2_WQImodel2.joblib')

model = joblib.load('6_Features_model.joblib')

'''
stage1Models = joblib.load('stage1_model.joblib')
stage2Model  = joblib.load('stage2_model.joblib')
stage2Pre    = joblib.load('stage2_preprocessor.joblib')
keepCols     = joblib.load('stage1_keep_cols.joblib')
'''

buffer = []  # 用來存儲四行數據

def align_categorical(cheap_df, preprocessor):
    cheap_df_aligned = cheap_df.copy()
    ohe_categories = preprocessor.named_transformers_['cat'].categories_
    cat_cols = preprocessor.transformers_[1][2]

    for col, cats in zip(cat_cols, ohe_categories):
        val = cheap_df_aligned[col].iloc[0]
        if val not in cats:
            cheap_df_aligned[col] = cats[0]  # 使用訓練資料第一個類別
    return cheap_df_aligned

while True:
    try:
        # 讀取 Arduino 的輸出 (放大鏡)
        data = ser.readline().decode().strip()
        
        if data:
            print("收到數據",data)
            buffer.append(data)
            
            if len(buffer) == 4:
                try:
                    # 讀取的資料
                    # 25 °C
                    # 2000 μs/cm
                    # 1.8 V
                    
                    temperature = float(buffer[0].split(" ")[0])
                    ec =          float(buffer[1].split(" ")[0])
                    voltage =     float(buffer[2].split(" ")[0])
                    ph =          float(buffer[3].split(" ")[0])
                    do =          float(buffer[4].split(" ")[0])
                    
                    # ===========================================
                    '''
                    # 預測 6種資料 的資料
                    cheap_df = pd.DataFrame([{
                        "Temperature": temperature,
                        "PH": ph,
                        "EC": ec,
                        "Degree": 0.0,
                        "RPI": 0.0,
                        "Level": "66",
                        "Code": "1006"
                    }])

                    predict = model.predict(cheap_df.values)
                    bod = round(predict[0][0], 2)
                    cod = round(predict[0][1], 2)
                    nhn = round(predict[0][2], 2)
                    tp  = round(predict[0][3], 2)
                    tb  = round(predict[0][4], 2)
                    tn  = round(predict[0][5], 2)
                    
                    # 預測 DO
                    # do = float(stage2Model.predict(X_stage2)[0])
                    # do = round(do, 2)
                    do = round(14.6
                               -0.41*temperature
                               +0.00799*pow(temperature,2)
                               -0.000077774*pow(temperature,3), 2)
                    '''
                    # ===========================================
                    
                    # 預測分數的資料
                    ScoreData = pd.DataFrame({
                        "Temperature": [temperature],
                        "EC": [ec],
                        "PH": [ph],
                        "DO": [do]
                    })
                    
                    # 使用RF模型進行預測
                    score = stage1_WQImodel.predict(ScoreData)
                    predicted_params = pd.DataFrame(score, columns=[
                        'DO_titration', 'BOD', 'COD', 'TSS', 'Turbidity',
                        'Ammonia', 'Nitrite', 'Nitrate', 'TP', 'TN', 'E_coli'
                    ])
                    score2 = pd.concat([ScoreData.reset_index(drop=True), predicted_params], axis=1)
                    wqi_score = stage2_WQImodel.predict(score2)
                    wqi_score = round(wqi_score[0], 2)
                        
                    # 目前時間
                    now_time = datetime.now().strftime('%Y-%m-%d %H:%M')
                    
                    # 顯示預測結果
                    print("預測數據", do, "mg/L")
                    # print("預測數據", bod)
                    # print("預測數據", cod)
                    # print("預測數據", nhn)
                    # print("預測數據", tp)
                    # print("預測數據", tb)
                    # print("預測數據", tn)
                    print("預測結果", wqi_score, "Score")
                    print("目前時間", now_time, '\n')
                    payload = {
                        "temperature": temperature,
                        "ec": ec,
                        "ph": ph,
                        "do": do,
                        # "bod": bod,
                        # "cod": cod,
                        # "nhn": nhn,
                        # "tp": tp,
                        # "tb": tb,
                        # "tn": tn,
                        "score": wqi_score,
                        "now_time": now_time
                    }
                    
                    # 用 POST 送到 FastAPI
                    response = requests.post(
                        "https://waterfastapi-525445101445.asia-east1.run.app/receive-data",  # 後端 POST /receive-data
                        json=payload
                    )
                    time.sleep(1)
                    
                except Exception as e:
                    print("解析錯誤:", e)
                
                buffer = []
                
    except Exception as e:
        print("發生錯誤:", e)
        break