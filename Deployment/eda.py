import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from PIL import Image

def run():

    st.title("FIFA 2022 Player Rating Prediction", width='stretch', text_alignment='center')

    # Tambahkan gambar 
    img = Image.open('football.jpg')
    st.image(img, caption='FIFA 2022', width='stretch')

    # Load Dataset 
    data = pd.read_csv('https://raw.githubusercontent.com/FTDS-learning-materials/phase-1/refs/heads/v2.3/w1/P1W1D1PM%20-%20Machine%20Learning%20Problem%20Framing.csv')
    st.dataframe(data)

    # Menampilkan grafik plot
    st.write('## Plot Attacking Work Rate')
    fig = plt.figure(figsize=(15,6))
    sns.countplot(x = 'AttackingWorkRate', data=data)
    st.pyplot(fig)

    # Membuat chart berdasarkan opsi user
    st.write('## Histogram Berdasarkan Input User')
    options = st.selectbox('Pilih kolom untuk ditampilkan : ', ('Age', 'Overall'))
    fig = plt.figure(figsize=(15,8))
    sns.histplot(data[options], bins=20, kde=True)
    st.pyplot(fig)

    # Pake plotly
    st.write('## Scatter Plot dengan Plotly')
    fig = px.scatter(data, x='ValueEUR', y='Overall', hover_data= ['Name', 'Age'])
    st.plotly_chart(fig)

if __name__ == "__main__" : 
    run()