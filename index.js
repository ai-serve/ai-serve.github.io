class MyModel {

    constructor() {
        this.modelUrl = "./model/model.json";
        this.modelVersion = "4.2.1";
        this.model = null;
        this.loading = null;
    }

    /** Loads and warms up the model once. Safe to call repeatedly. */
    load() {
        if (!this.loading) {
            this.loading = (async () => {
                try {
                    await tf.setBackend("webgl");
                } catch (e) {
                    console.warn("WebGL unavailable, using default backend", e);
                }
                await tf.ready();
                console.log("Tensorflow backend: " + tf.getBackend());

                this.model = await tf.loadGraphModel(this.modelUrl);

                const warmup = this.model.predict(tf.zeros([1, 224, 224, 3]));
                const res = await warmup.data();
                warmup.dispose();
                console.log("Warmed up!!! Result for zeros: " + res);
            })().catch((err) => {
                this.loading = null; // allow a retry
                throw err;
            });
        }
        return this.loading;
    }

    /**
     * Resizes an image tensor to the model's input: [1, 224, 224, 3]
     * @param {tf.Tensor3D} pixelData
     */
    preprocessImage(pixelData) {
        const targetDim = 224;
        return tf.tidy(() =>
            tf.image.resizeBilinear(pixelData, [targetDim, targetDim]).expandDims(0)
        );
    }

    /**
     * @param {tf.Tensor3D} pixelData
     * @param {number} threshold
     * @returns {Promise<"male" | "female">}
     */
    async getPredict(pixelData, threshold = 0.649) {
        const input = this.preprocessImage(pixelData);
        const output = this.model.predict(input);
        const [score] = await output.data();
        input.dispose();
        output.dispose();
        return score > threshold ? "male" : "female";
    }
}

class PredictionApp {

    constructor() {
        this.model = new MyModel();

        this.input = document.getElementById("file-input");
        this.dropzone = document.getElementById("dropzone");
        this.img = document.getElementById("fileImage");
        this.button = document.getElementById("upload-button");
        this.result = document.getElementById("result");
        this.kicker = document.getElementById("result-kicker");
        this.value = document.getElementById("result-value");
        this.versionEl = document.getElementById("model_version");

        this.objectUrl = null;
        this.imageReady = false;
        this.busy = false;

        this.img.onload = () => {
            this.imageReady = true;
            this.dropzone.classList.add("has-image");
            this.button.disabled = false;
        };
        this.img.onerror = () => {
            this.imageReady = false;
            this.dropzone.classList.remove("has-image");
            this.setState("error", "Couldn't read that image. Try a JPG or PNG.", "\u2014");
        };

        // Start fetching the model as soon as the user reaches for the file picker
        this.input.addEventListener("click", () => this.warmUp());
        this.input.addEventListener("change", () => this.previewFile());
        this.button.addEventListener("click", () => this.processImage());
        this.bindDragAndDrop();
    }

    warmUp() {
        this.model.load().catch((err) => console.error("Model failed to load", err));
    }

    setState(state, kicker, value) {
        this.result.dataset.state = state;
        this.kicker.textContent = kicker;
        this.value.textContent = value;
    }

    previewFile() {
        const file = this.input.files && this.input.files[0];
        if (!file) return; // picker was cancelled

        this.warmUp();

        if (this.objectUrl) URL.revokeObjectURL(this.objectUrl);
        this.objectUrl = URL.createObjectURL(file);

        this.imageReady = false;
        this.button.disabled = true;
        this.setState("idle", "Your result will appear here", "\u2014");
        this.img.src = this.objectUrl;
    }

    async processImage() {
        if (!this.imageReady || this.busy) return;

        this.busy = true;
        this.button.disabled = true;
        this.setState("busy", "Processing image\u2026", "\u2026");
        await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0))); // let the UI paint

        let tfImg = null;
        try {
            await this.model.load();
            tfImg = tf.browser.fromPixels(this.img);
            const prediction = await this.model.getPredict(tfImg);
            this.showPrediction(prediction);
        } catch (err) {
            console.error(err);
            this.setState("error", "Something went wrong. Try again or use another image.", "\u2014");
        } finally {
            if (tfImg) tfImg.dispose();
            this.busy = false;
            this.button.disabled = false;
        }
    }

    showPrediction(prediction) {
        this.versionEl.textContent = this.model.modelVersion;
        this.setState("done", "This is a picture of a", prediction);
    }

    bindDragAndDrop() {
        const dz = this.dropzone;
        ["dragenter", "dragover"].forEach((type) =>
            dz.addEventListener(type, (e) => {
                e.preventDefault();
                dz.classList.add("is-over");
            })
        );
        ["dragleave", "drop"].forEach((type) =>
            dz.addEventListener(type, (e) => {
                e.preventDefault();
                dz.classList.remove("is-over");
            })
        );
        dz.addEventListener("drop", (e) => {
            const files = e.dataTransfer && e.dataTransfer.files;
            if (!files || !files[0] || !files[0].type.startsWith("image/")) return;
            this.input.files = files;
            this.previewFile();
        });
    }
}

let myApp = new PredictionApp();