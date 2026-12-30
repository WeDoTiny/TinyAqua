# Security

This pre-release is not a hardened public deployment. Do not enter credentials or sensitive data. It requires no API keys and cloud image/text generation is intentionally disabled. The browser stores simulation preferences in localStorage and selected images in IndexedDB, scoped to its origin; clearing website data removes them. Imported images are constrained to supported raster formats and size limits. Camera access is user-triggered, audio is not captured, and permissions remain controlled by the browser. Third-party model downloads remain optional, initiated by explicit AI actions; no AI runtime is preloaded automatically.

After the owner creates an authorized private security-reporting channel, report issues privately through that channel. Include the revision, environment, repro steps and impact, not secrets. Do not disclose exploit details publicly before mitigation. No security certification or unsupported vulnerability-free claim is made. 
