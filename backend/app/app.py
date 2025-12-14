from flask import Flask
from flask_cors import CORS
from controllers.weather_controller import weather_bp

app = Flask(__name__)
CORS(app)  # Дозволяє запити з будь-якого фронтенду

app.register_blueprint(weather_bp)

if __name__ == "__main__":
    app.run(debug=True)
