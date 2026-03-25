import pandas as pd
import streamlit as st

from pathlib import Path
from config.config import ARTIFACT_PIPELINE
from src.utils.io import load_artifact
from src.data.loader import feature_engineering
@st.cache_resource
def load_pipeline():
    try:
        return load_artifact(ARTIFACT_PIPELINE)
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        st.stop()


def main():
    st.title("ASG5-Luna-SpaceshipTitanic")

    model = load_pipeline()

    col1, col2 = st.columns(2)

    with col1:
        passenger_id=st.text_input("PassengerId", value="0001_01")
        home_planet=st.selectbox("HomePlanet", ["Earth","Europa","Mars"], index=0)
        cryosleep=st.selectbox("CryoSleep", [True,False], index=1)
        cabin=st.text_input("Cabin (Deck/Num/Side)", value="B/0/P")
        destination=st.selectbox("Destination", ["TRAPPIST-1e","PSO J318.5-22","55 Cancri e"], index=0)
        age=st.number_input("Age", min_value=0, max_value=100, value=30)
        vip=st.selectbox("VIP Status", [True,False], index=1)
    with col2:
        room_service=st.number_input("RoomService bill", value=0.0)
        food_court=st.number_input("FoodCourt bill", value=0.0)
        shopping_mall=st.number_input("ShoppingMall bill", value=0.0)
        spa=st.number_input("Spa bill", value=0.0)
        vr_deck=st.number_input("VRDeck bill", value=0.0)
        name=st.text_input("Passenger Name", value="Joko")

    if st.button("Make Prediction"):
        features = pd.DataFrame([{
            'PassengerId': passenger_id, 'HomePlanet': home_planet, 'CryoSleep': cryosleep,
            'Cabin': cabin, 'Destination': destination, 'Age': age, 'VIP': vip,
            'RoomService': room_service, 'FoodCourt': food_court, 
            'ShoppingMall': shopping_mall, 'Spa': spa, 'VRDeck': vr_deck, 'Name': name
        }])

        df = feature_engineering(features)
        prediction = model.predict(df)[0]

        result = "Transported" if prediction == 1 else "Not Transported"
        if result == "Transported":
            st.success(f"Predicted Result: {result}")
        else:
            st.error(f"Predicted Result: {result}")

    

if __name__ == "__main__":
    main()
