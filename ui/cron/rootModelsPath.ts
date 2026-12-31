import fs from 'fs';
import path from 'path';

// Shared by the job launcher and the UI, which do not load the Python root .env.
export const getRootEnvModelsPath = async (toolkitRoot: string) => {
  try {
    const text = await fs.promises.readFile(path.join(toolkitRoot, '.env'), 'utf8');
    let found = '';
    for (const line of text.split(/\r?\n/)) {
      const m = line.match(/^\s*(?:export\s+)?MODELS_PATH\s*=\s*(.*)$/);
      if (!m) continue;
      const value = m[1].trim();
      const quoted = value.match(/^(['"])(.*)\1/);
      found = quoted ? quoted[2] : value.replace(/\s+#.*$/, '').trim();
    }
    return found;
  } catch {
    return '';
  }
};
