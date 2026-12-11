import React from "react";
import { createRoot } from "react-dom/client";
import { Editor } from "ketcher-react";
import { StandaloneStructServiceProvider } from "ketcher-standalone";
import "ketcher-react/dist/index.css";

const provider = new StandaloneStructServiceProvider();

function App() {
  return <Editor staticResourcesUrl="." structServiceProvider={provider} onInit={(instance) => {
    window.ketcher = instance;
    window.parent.postMessage({type: "bioisostere:ketcher-ready"}, location.origin);
  }} />;
}

window.addEventListener("message", async (event) => {
  if (event.origin !== window.location.origin) return;
  if (!event.data || event.data.type !== "bioisostere:get-smiles") return;
  try {
    if (!window.ketcher) throw new Error("Ketcher is still loading");
    const smiles = await window.ketcher.getSmiles();
    window.parent.postMessage({type: "bioisostere:smiles", requestId: event.data.requestId, smiles}, location.origin);
  } catch (error) {
    window.parent.postMessage({type: "bioisostere:smiles", requestId: event.data.requestId, error: String(error.message || error)}, location.origin);
  }
});

createRoot(document.getElementById("root")).render(<App />);
