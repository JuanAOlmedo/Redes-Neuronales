import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageDraw
import csv
import subprocess

CANVAS_SIZE = 280
BRUSH_SIZE = 10
INPUT_SIZE = 32

class DigitRecognizer:

    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Digit Recognizer")
        self.root.geometry("500x650")
        self.root.resizable(False, True)
        self.prediction_timer = None

        self.image = Image.new(
            "L", (CANVAS_SIZE, CANVAS_SIZE), 0
        )
        self.draw = ImageDraw.Draw(self.image)

        self.last_x = None
        self.last_y = None

        self.canvas = tk.Canvas(
            root,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg="black",
            cursor="pencil",
            highlightthickness=0
        )
        self.canvas.pack(pady=10)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_position)

        buttons = tk.Frame(root)
        buttons.pack(pady=15)

        tk.Button(
            buttons,
            text="Clear",
            width=12,
            command=self.clear
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            buttons,
            text="Recognize",
            width=12,
            command=self.recognize
        ).pack(side=tk.LEFT, padx=5)

        self.result = tk.Label(
            root,
            text="Draw a digit!",
            font=("Arial", 18, "bold")
        )
        self.result.pack(pady=10)

        self.probabilities = tk.Frame(root)
        self.probabilities.pack(fill=tk.X, padx=40, pady=5)

        self.probability_labels = []

        for i in range(10):
            row = tk.Frame(self.probabilities)
            row.pack(fill=tk.X, pady=2)

            tk.Label(
                row, text=str(i), width=3
            ).pack(side=tk.LEFT)

            label = tk.Label(
                row,
                text="--",
                width=10,
                anchor="e"
            )
            label.pack(side=tk.RIGHT)

            self.probability_labels.append(label)

    def paint(self, event):
        x, y = event.x, event.y
        r = BRUSH_SIZE // 2

        if self.last_x is not None:
            self.canvas.create_line(
                self.last_x, self.last_y, x, y,
                fill="white",
                width=BRUSH_SIZE,
                capstyle=tk.ROUND,
                smooth=True
            )

            self.draw.line(
                (self.last_x, self.last_y, x, y),
                fill=255,
                width=BRUSH_SIZE
            )

        self.canvas.create_oval(
            x-r, y-r, x+r, y+r,
            fill="white",
            outline="white"
        )

        self.draw.ellipse(
            (x-r, y-r, x+r, y+r),
            fill=255
        )

        self.last_x = x
        self.last_y = y
        if self.prediction_timer is not None:
            self.root.after_cancel(self.prediction_timer)

        self.prediction_timer = self.root.after(
            100,
            self.recognize
        )


    def reset_position(self, event):
        self.last_x = None
        self.last_y = None

    def clear(self):
        self.canvas.delete("all")

        self.image = Image.new(
            "L", (CANVAS_SIZE, CANVAS_SIZE), 0
        )
        self.draw = ImageDraw.Draw(self.image)

        self.result.config(text="Draw a digit!")

        for label in self.probability_labels:
            label.config(text="--")
        if self.prediction_timer is not None:
            self.root.after_cancel(self.prediction_timer)
            self.prediction_timer = None

    def preprocess(self):
        bbox = self.image.getbbox()

        if bbox is None:
            return None

        digit = self.image.crop(bbox)

        # Redimensionar manteniendo proporciones
        digit.thumbnail(
            (28, 28),
            Image.Resampling.LANCZOS
        )

        # Centrar en una imagen de 32x32
        output = Image.new(
            "L", (INPUT_SIZE, INPUT_SIZE), 0
        )

        x = (INPUT_SIZE - digit.width) // 2
        y = (INPUT_SIZE - digit.height) // 2

        output.paste(digit, (x, y))

        return output

    def save_csv(self, image):
        pixels = list(image.getdata())

        with open("predict.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(pixels)

    def run_prediction(self):
        subprocess.run(
            ["./neural_networks"],
            check=True,
            capture_output=True,
            text=True
        )

    def read_result(self):
        with open("res.csv", "r", newline="") as f:
            reader = csv.reader(f)
            row = next(reader)

        prediction = int(row[0])
        probabilities = [float(value) for value in row[1:11]]

        return prediction, probabilities

    def recognize(self):
        self.prediction_timer = None
        processed = self.preprocess()

        if processed is None:
            messagebox.showwarning(
                "Empty canvas",
                "Please draw a digit first."
            )
            return

        try:
            # 1. Guardar imagen
            self.save_csv(processed)

            # 2. Ejecutar CNN en C++
            self.run_prediction()

            # 3. Leer resultado
            prediction, probabilities = self.read_result()

            # Mostrar predicción
            self.result.config(
                text=f"Prediction: {prediction}"
            )

            # Mostrar probabilidades
            for label, probability in zip(
                self.probability_labels,
                probabilities
            ):
                label.config(
                    text=f"{probability * 100:.2f}%"
                )

        except Exception as e:
            messagebox.showerror(
                "Prediction error",
                str(e)
            )


root = tk.Tk()
app = DigitRecognizer(root)
root.mainloop()
