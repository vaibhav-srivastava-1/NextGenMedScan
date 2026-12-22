"""Development entry. Waitress is added with the production-server phase."""

from app import create_app

app = create_app()

if __name__ == "__main__":
    app.run(debug=True)
