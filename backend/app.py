from flask import Flask, render_template
from flask_socketio import SocketIO

app = Flask(__name__)
socketio = SocketIO(app)

@app.route('/')
def index():
    return render_template('index.html')  # Serve the HTML file from the templates folder

@socketio.on('process_frame')
def process_frame(frame):
    # Process the frame (e.g., run your model)
    # For now, just return a placeholder response
    return "Processed frame result"

if __name__ == '__main__':
    socketio.run(app, debug=True)
