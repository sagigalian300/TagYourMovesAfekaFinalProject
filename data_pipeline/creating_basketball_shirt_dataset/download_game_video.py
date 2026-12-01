"""
Basketball Game Video Downloader from YouTube.

Downloads a video in at least 720p (or best available HD/FHD quality)
and saves it directly as 'game_video.mp4' for dataset extraction.
"""

import os
import sys
import yt_dlp

# Configuration
OUTPUT_FILENAME = "game_video.mp4"
# Replace with your basketball game YouTube URL
YOUTUBE_URL = "https://www.youtube.com/watch?v=YOUR_VIDEO_ID_HERE"


def download_youtube_video(url: str, output_path: str):
    print(f"[Info] Starting download from: {url}")
    
    ydl_opts = {
        # Select best mp4 video with height >= 720p, combined with best audio
        'format': 'bestvideo[height>=720][ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
        'outtmpl': output_path,
        'merge_output_format': 'mp4',
        'quiet': False,
        'no_warnings': False,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print(f"\n[Success] Video successfully saved as '{output_path}'!")
    except Exception as e:
        print(f"\n[Error] Failed to download video: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        video_url = sys.argv[1]
    else:
        video_url = YOUTUBE_URL

    if "YOUR_VIDEO_ID_HERE" in video_url and len(sys.argv) <= 1:
        print("[Warning] Please provide a valid YouTube URL!")
        print("Usage: python download_game_video.py <YOUTUBE_URL>")
        sys.exit(1)

    download_youtube_video(video_url, OUTPUT_FILENAME)