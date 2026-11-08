import os

from pytubefix import YouTube

def download_youtube_audio(url: str, directory: str) -> str:
    os.makedirs(directory, exist_ok=True)
    yt = YouTube(url)
    print(f"  Video title: {yt.title}")
    stream = yt.streams.get_audio_only()
    filename = "yt_audio.mp3"
    stream.download(output_path=directory, filename=filename)
    return os.path.join(directory, filename)

if __name__ == "__main__":
    url = "https://www.youtube.com/watch?v=xelBYEPeooA"
    directory = "youtube_audio"
    download_youtube_audio(url, directory)
