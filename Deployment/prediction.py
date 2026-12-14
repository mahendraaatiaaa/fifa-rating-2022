import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json

# Load all files

with open('model_lin_reg.pkl', 'rb') as file_1:
  model_lin_reg = pickle.load(file_1)

with open('model_scaler.pkl', 'rb') as file_2:
  model_scaler = pickle.load(file_2)

with open('model_encoder.pkl','rb') as file_3:
  model_encoder = pickle.load(file_3)

with open('list_num_cols.txt', 'r') as file_4:
  list_num_cols = json.load(file_4)

with open('list_cat_cols.txt', 'r') as file_5:
  list_cat_cols = json.load(file_5)

def run():
    with st.form('form fifa 20233'):
      nama = st.text_input('Nama : ', '')
      age = st.number_input('Umur : ', min_value=10, max_value=60, value=25)
      height = st.number_input('Tinggi Badan : ', min_value=100, max_value=198, value=170)
      weight = st.number_input('Berat Badan : ', min_value=45, max_value=90, value=55)
      price = st.number_input('Harga Pemain : ', min_value=15, max_value=70, value=25)
      attacking = st.selectbox('Attacking Work Rate : ', ('Low', 'Medium', 'High'))
      defensive = st.selectbox('Defensive Work Rate : ', ('Low', 'Medium', 'High'))
      passing = st.slider('Pace Total : ', 0, 100, 70)
      shooting = st.slider('Shooting Total : ', 0, 100, 70)
      dribbling = st.slider('Dribbling : ', 0, 100, 70)
      defending = st.slider('Defending : ', 0, 100, 70)
      physicality = st.slider('Physicality : ', 0, 100, 70)

      submit = st.form_submit_button("Let's Predict!")

    data_inf = {
        'Name': nama,
        'Age': age,
        'Height': height,
        'Weight': weight,
        'Price': price,
        'AttackingWorkRate': attacking,
        'DefensiveWorkRate': defensive,
        'PaceTotal': passing,
        'ShootingTotal': shooting,
        'PassingTotal': passing,
        'DribblingTotal': dribbling,
        'DefendingTotal': defending,
        'PhysicalityTotal': physicality
    }

    data_inf = pd.DataFrame([data_inf])
    st.dataframe(data_inf)

    if submit:
        # Split between numerical columns and categorical columns
        data_inf_num = data_inf[list_num_cols]
        data_inf_cat = data_inf[list_cat_cols]

        ## Feature Scaling
        data_inf_num_scaled = model_scaler.transform(data_inf_num)

        ## Feature Encoding
        data_inf_cat_encoded = model_encoder.transform(data_inf_cat)

        ## Concate
        data_inf_final = np.concatenate([data_inf_num_scaled, data_inf_cat_encoded], axis=1)

        # Predict using Linear Regression
        y_pred_inf = model_lin_reg.predict(data_inf_final)

        st.write('## Rating: ', str(int(y_pred_inf[0])))

if __name__ == "__main__":
  run()