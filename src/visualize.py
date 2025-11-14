"""
Visualization Module for Speaker Diarization

Provides a simple web interface to display speaker turns and transcripts.
"""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import json
import os

def create_timeline_html(diarization_data):
    """
    Generate HTML for timeline visualization.

    Args:
        diarization_data (list): List of diarization entries

    Returns:
        str: HTML string
    """
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Speaker Diarization Timeline</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            .timeline { position: relative; height: 400px; border: 1px solid #ccc; margin: 20px 0; }
            .segment { position: absolute; height: 50px; cursor: pointer; border-radius: 5px; }
            .speaker-target { background-color: #4CAF50; }
            .speaker-other { background-color: #2196F3; }
            .transcript { margin-top: 20px; }
            .turn { margin: 10px 0; padding: 10px; border-left: 5px solid #ccc; }
        </style>
    </head>
    <body>
        <h1>Speaker Diarization Timeline</h1>
        <div class="timeline" id="timeline"></div>
        <div class="transcript" id="transcript"></div>

        <script>
            const data = """ + json.dumps(diarization_data) + """;

            function renderTimeline() {
                const timeline = document.getElementById('timeline');
                const maxTime = Math.max(...data.map(d => d.end));

                data.forEach(segment => {
                    const div = document.createElement('div');
                    div.className = 'segment ' + (segment.speaker === 'Target' ? 'speaker-target' : 'speaker-other');
                    div.style.left = (segment.start / maxTime * 100) + '%';
                    div.style.width = ((segment.end - segment.start) / maxTime * 100) + '%';
                    div.style.top = segment.speaker === 'Target' ? '10px' : '70px';
                    div.title = `${segment.speaker}: ${segment.text}`;
                    div.onclick = () => alert(`${segment.speaker} (${segment.start.toFixed(2)}s - ${segment.end.toFixed(2)}s): ${segment.text}`);
                    timeline.appendChild(div);
                });
            }

            function renderTranscript() {
                const transcript = document.getElementById('transcript');
                data.forEach(segment => {
                    const div = document.createElement('div');
                    div.className = 'turn';
                    div.innerHTML = `<strong>${segment.speaker}</strong> (${segment.start.toFixed(2)}s - ${segment.end.toFixed(2)}s): ${segment.text}`;
                    transcript.appendChild(div);
                });
            }

            renderTimeline();
            renderTranscript();
        </script>
    </body>
    </html>
    """
    return html

# FastAPI route for visualization
def add_visualization_route(app: FastAPI):
    @app.get("/visualize", response_class=HTMLResponse)
    async def visualize(diarization_file: str = None):
        """
        Visualize diarization results.

        Args:
            diarization_file (str): Path to diarization.json file
        """
        if not diarization_file or not os.path.exists(diarization_file):
            return HTMLResponse("<h1>Error: Diarization file not found</h1>", status_code=404)

        with open(diarization_file, 'r') as f:
            data = json.load(f)

        html = create_timeline_html(data)
        return HTMLResponse(html)
