from flask import Blueprint, jsonify
from models.weather_model import WeatherModel

weather_bp = Blueprint("weather", __name__, url_prefix="/api/weather")

weather = WeatherModel()

@weather_bp.route("/analysis/<city>")
def analysis(city):
    d, e = weather.get_analysis_data(city)
    return jsonify(d if e is None else {"error": e})


@weather_bp.route("/correlation/<city>")
def correlation(city):
    d, e = weather.get_correlation_data(city)
    return jsonify(d if e is None else {"error": e})


@weather_bp.route("/distribution/<city>")
def dist(city):
    d, e = weather.get_distribution_data(city)
    return jsonify(d if e is None else {"error": e})


@weather_bp.route("/outliers/<city>")
def outliers(city):
    d, e = weather.get_outliers_data(city)
    return jsonify(d if e is None else {"error": e})


@weather_bp.route("/regression/<city>")
def regression(city):
    d, e = weather.get_regression_data(city)
    return jsonify(d if e is None else {"error": e})


# =====================
# 👇 ML
# =====================
@weather_bp.route("/ml/train/<city>", methods=["POST"])
def train(city):
    d, e = weather.train_ml_model(city)
    return jsonify(d if e is None else {"error": e})




@weather_bp.route("/ml/forecast/<city>")
def forecast(city):
    data, err = weather.ml_forecast(city)
    return jsonify(data if err is None else {"error": err})