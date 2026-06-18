from flask import Flask, render_template, request
import os
import pickle
import re
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


app = Flask(__name__)


# ======================
# PATHS
# ======================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


NEWS_MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "model",
    "fake_news_model.pkl"
)


VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "..",
    "model",
    "vectorizer.pkl"
)


IMAGE_MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "..",
    "deepfake_image",
    "model",
    "deepfake_image_model.h5"
)


UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "static",
    "uploads"
)


os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)



# ======================
# LOAD MODELS
# ======================

news_model = pickle.load(
    open(NEWS_MODEL_PATH,"rb")
)


vectorizer = pickle.load(
    open(VECTORIZER_PATH,"rb")
)


image_model = load_model(
    IMAGE_MODEL_PATH
)



# ======================
# FUNCTIONS
# ======================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        "[^a-zA-Z]",
        " ",
        text
    )

    return text



def check_image(img_path):

    img = image.load_img(
        img_path,
        target_size=(128,128)
    )

    arr = image.img_to_array(img)

    arr = arr / 255.0

    arr = np.expand_dims(
        arr,
        axis=0
    )


    prediction = image_model.predict(arr)[0][0]


    print(
        "IMAGE PREDICTION:",
        prediction
    )


    if prediction >= 0.5:

        return "REAL IMAGE"

    else:

        return "FAKE IMAGE"




# ======================
# HOME
# ======================

@app.route(
    "/",
    methods=["GET","POST"]
)


def home():


    news_result = None

    image_result = None

    reasons = []

    references = []



    if request.method == "POST":



        # NEWS BUTTON


        if "news_button" in request.form:


            news = request.form.get(
                "news"
            )


            cleaned = clean_text(news)


            vector = vectorizer.transform(
                [cleaned]
            )


            output = news_model.predict(
                vector
            )[0]



            if output == 1:


                news_result = "REAL NEWS"


                reasons = [

                    "Reliable news writing style detected.",

                    "Similar to trusted news articles.",

                    "No fake pattern found."

                ]


            else:


                news_result = "FAKE NEWS"


                reasons = [

                    "Suspicious information detected.",

                    "Fake news pattern found.",

                    "Needs verification."

                ]



            references = [

                "https://www.reuters.com",

                "https://www.bbc.com/news",

                "https://news.google.com"

            ]




        # IMAGE BUTTON


        if "image_button" in request.form:


            file = request.files.get(
                "image"
            )


            if file and file.filename:


                path = os.path.join(
                    UPLOAD_FOLDER,
                    file.filename
                )


                file.save(path)


                image_result = check_image(
                    path
                )




    return render_template(

        "index.html",

        news_result=news_result,

        image_result=image_result,

        reasons=reasons,

        references=references

    )




if __name__=="__main__":

    app.run(debug=True)