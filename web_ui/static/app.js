const form = document.getElementById("pipeline-form");
const input = document.getElementById("image-input");
const button = document.getElementById("run-button");
const statusText = document.getElementById("status-text");

const backendUsed = document.getElementById("backend-used");
const compressionRatio = document.getElementById("compression-ratio");
const encodingEfficiency = document.getElementById("encoding-efficiency");
const losslessStatus = document.getElementById("lossless-status");
const lineSummary = document.getElementById("line-summary");
const bitSummary = document.getElementById("bit-summary");
const ocrText = document.getElementById("ocr-text");
const recoveredText = document.getElementById("recovered-text");

function setStatus(text, state) {
  statusText.textContent = text;
  statusText.className = `status ${state}`;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const file = input.files?.[0];
  if (!file) {
    setStatus("Choose a document image before running the pipeline.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  button.disabled = true;
  setStatus(`Running OCR and compression for ${file.name}...`, "running");

  try {
    const response = await fetch("/run", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Pipeline request failed.");
    }

    backendUsed.textContent = payload.backend_used;
    compressionRatio.textContent = payload.compression_ratio.toFixed(4);
    encodingEfficiency.textContent = payload.encoding_efficiency.toFixed(4);
    losslessStatus.textContent = payload.lossless ? "Yes" : "No";
    lineSummary.textContent = `${payload.lines_detected} lines, ${payload.characters_detected} chars`;
    bitSummary.textContent = `${payload.compressed_bits} / ${payload.original_bits} bits`;
    ocrText.textContent = payload.ocr_text;
    recoveredText.textContent = payload.recovered_text;

    setStatus(`Completed pipeline run for ${payload.filename}.`, "success");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    button.disabled = false;
  }
});
