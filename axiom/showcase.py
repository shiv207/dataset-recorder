"""Run a single-object benchmark and film separate unselected workshop trials."""
import json
import sys
from .transfer import CACHE, evaluate


def export(folder, reports, *, frames_name="film.frames", output_name="pickups.mp4"):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    sys.path.insert(0,str(CACHE/"video-tools"))
    import imageio_ffmpeg as ff
    path = folder/output_name
    font = ImageFont.truetype("segoeuib.ttf", 27)
    small = ImageFont.truetype("segoeui.ttf", 21)
    writer = ff.write_frames(str(path),(960,600),fps=10,codec="libx264",
                             macro_block_size=1,output_params=["-movflags","+faststart"])
    writer.send(None)
    count = 0
    try:
        for i,row in enumerate(reports):
            if "calibration_error" in row:
                print("Calibration failed",row["seed"])
                continue
            frames = folder/frames_name/f"{i:03d}"
            sequence = json.loads((frames/"frames.json").read_bytes())
            for j,step in enumerate(sequence+[sequence[-1]]*10):
                canvas = Image.new("RGB",(960,600),"#101923")
                draw = ImageDraw.Draw(canvas)
                with Image.open(frames/f'{step["step"]:03d}.jpg') as im:
                    canvas.paste(im.resize((512,512), Image.Resampling.LANCZOS),(24,44))
                def line(y, text, color="white", face=small):
                    draw.text((565,y),text,font=face,fill=color)
                line(48,"AXIOM    /    ISAAC SIM","#86dbcd",font)
                line(104,f'Workshop   /   seed {row["seed"]}',"#b3c8da")
                line(180,row["instruction"],face=font)
                line(273,'Suction      '+('ON' if step["suction"] else 'OFF'))
                line(316,'Attached    '+('YES' if step["attached"] else 'NO'))
                line(359,f'Block lift     {1000*step["height_m"]:.1f} mm')
                if j>=len(sequence):
                    line(471,"Lift verified" if row["success"] else "Lift failed",
                         "#86dbcd" if row["success"] else "#ffac91",font)
                writer.send(canvas.tobytes())
                count+=1
    finally:
        writer.close()
    video=cv2.VideoCapture(str(path))
    decoded=0
    while video.read()[0]:
        decoded+=1
    video.release()
    if not count or decoded!=count:
        raise ValueError("Incomplete film")
    print("Verified",decoded,"frames",path)


if __name__ == "__main__":
    root=CACHE/"transfer-v3"
    model=root/json.loads((root/"selection.json").read_bytes())["checkpoint"]
    folder=root/"benchmark-1"
    evaluate(folder,"single",model,"test",5200000,100,objects=1,faint=True)
    result=evaluate(folder,"film",model,"workshop",5201000,3,objects=3,faint=True,capture=3)
    if not (folder/"pickups.mp4").exists():
        export(folder,result["rollouts"])
