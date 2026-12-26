import streamlit as st
import tensorflow as tf
import numpy as np

# Tensorflow Model Prediction
def model_prediction(test_image):
    model= tf.keras.models.load_model(r'model/trained_model.keras')
    image= tf.keras.preprocessing.image.load_img(test_image,target_size=(128,128))
    input_arr= tf.keras.preprocessing.image.img_to_array(image)
    input_arr= np.array([input_arr])  # Convert single image to batch
    prediction = model.predict(input_arr)
    result_index= np.argmax(prediction)
    return result_index

#Sidebar
st.sidebar.title("Dashboard")
app_mode= st.sidebar.selectbox("Select Page",["Home","About","Disease Recognition"])

#Home Page
if(app_mode=="Home"):
    st.header("PLANT DISEASE RECOGNITION SYSTEM")
    image_path= r"images/home_page.jpg"
    st.image(image_path,width="stretch")
    st.markdown("""
    Welcome to the plant Disease Recognition System! 

    Our mission is to help inidentifying plant disease efficiently. Upload an image of a plant, and our system will 
    analyze it to detect any signs of disease, Together, let's protect our crops and ensure a healthier harvest!

    ### How It works
    1. ** Upload Image:** Go to the ** Dosease Recognition** page and upload an image of a plant with suspected disease.
    2. **Analysis:** Our System Will process the image using advanced algorithms to identify potential disease.
    3. **Results:** view the results and recommendation for further action.

    #Why Choose Us?
    - **Accuracy:** Our system utilizes state-of-the-art machine learning techniques for accurate disease detection.
    - **User-Friendly:** Simple and Intutive interface for seamless user experience.
    - **Fast and Efficient:** Receive results in seconds, allowing for quick decision-making.

    ### Get Started
    Click on the **Disease Recognition page in the sidebar to upload an image and experience the power of our plant Disease Recognition System!

    ### About Us
    learn more about the project, our team, and our goals on the **About** page.
    """)

#About Page
elif(app_mode=="About"):
 st.header("About")
 st.markdown("""
#### About Dataset
This dataset contains three labels, "Healthy", "Powdery", "Rust" referring to plant conditions.
There is a total of 1530 images divided into train, test, and validation sets.
 """)


 #Prediction Page
elif(app_mode=="Disease Recognition"):
   st.header("Disease Recognition")
   test_image= st.file_uploader("Choose an image:")
   if (st.button("Show Image")):
      st.image(test_image,width="stretch")
   #Predict Button
   if(st.button("Predict")):
      st.balloons()
      st.write("Our Prediction")
      result_index= model_prediction(test_image)
      #Define Class
      class_name= ['healthy','powdery','rust']
      st.success("Model is predicting it's a {}".format(class_name[result_index]))