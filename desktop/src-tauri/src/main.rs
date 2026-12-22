#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    sync::Mutex,
};
use tauri::Manager;
use tauri_plugin_dialog::DialogExt;

struct Engine {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Engine {
    fn launch(app: &tauri::AppHandle) -> Result<Self, String> {
        #[cfg(not(feature = "custom-protocol"))]
        let mut cmd = {
            let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            let interpreter = if cfg!(windows) {
                ".venv/Scripts/python.exe"
            } else {
                ".venv/bin/python"
            };
            let mut c = Command::new(root.join(interpreter));
            c.current_dir(root).args(["-u", "-m", "src.desktop_engine"]);
            let _ = app;
            c
        };
        #[cfg(feature = "custom-protocol")]
        let mut cmd = {
            let mut root = app.path().resource_dir().map_err(|e| e.to_string())?;
            if cfg!(target_os = "linux") && !root.join("engine").is_dir() {
                let exe = std::env::current_exe().map_err(|e| e.to_string())?;
                root = exe
                    .parent()
                    .ok_or("Directorio de instalación desconocido")?
                    .to_owned();
            }
            let file = if cfg!(windows) {
                "engine/pyroddier-engine.exe"
            } else {
                "engine/pyroddier-engine"
            };
            Command::new(root.join(file))
        };
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = cmd
            .env("PYTHONUTF8", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Motor científico: {e}"))?;
        let input = child.stdin.take().ok_or("Sin entrada del motor")?;
        let output = BufReader::new(child.stdout.take().ok_or("Sin salida del motor")?);
        Ok(Self {
            child,
            input,
            output,
        })
    }

    fn exchange(&mut self, data: &Value) -> Result<Value, String> {
        writeln!(self.input, "{data}").map_err(|e| e.to_string())?;
        let mut line = String::new();
        self.output
            .read_line(&mut line)
            .map_err(|e| e.to_string())?;
        serde_json::from_str(&line)
            .map_err(|_| "El motor no respondió. Vuelve a abrir la sesión.".into())
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

type Session = Mutex<Option<Engine>>;

#[tauri::command]
async fn process(app: tauri::AppHandle, op: String, params: Value) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        // Only native file dialogs supply filesystem paths, never the webview.
        let file = match op.as_str() {
            "intra" | "extra" => app
                .dialog()
                .file()
                .add_filter("FITS", &["fit", "fits", "fts"])
                .blocking_pick_file(),
            "opd" => app
                .dialog()
                .file()
                .add_filter("OPD", &["opd"])
                .blocking_pick_file(),
            "compare" => app
                .dialog()
                .file()
                .add_filter("WinRoddier", &["txt"])
                .blocking_pick_file(),
            "export" => app
                .dialog()
                .file()
                .set_title("Carpeta para los resultados")
                .blocking_pick_folder(),
            "analyze" | "render" | "reset" | "info" => None,
            _ => return Err("Operación no admitida".to_string()),
        };
        if file.is_none()
            && matches!(
                op.as_str(),
                "intra" | "extra" | "opd" | "compare" | "export"
            )
        {
            return Ok(Value::Null);
        }
        let path = file
            .map(|p| p.into_path())
            .transpose()
            .map_err(|e| e.to_string())?;
        let state = app.state::<Session>();
        let mut session = state.lock().map_err(|_| "Sesión interrumpida")?;
        if session.is_none() {
            *session = Some(Engine::launch(&app)?);
        }
        match session
            .as_mut()
            .unwrap()
            .exchange(&json!({"op":op, "params":params, "path":path}))
        {
            Ok(value) => Ok(value),
            Err(e) => {
                *session = None;
                Err(e)
            }
        }
    })
    .await
    .map_err(|e| e.to_string())?
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Session::default())
        .invoke_handler(tauri::generate_handler![process])
        .run(tauri::generate_context!())
        .expect("No se pudo iniciar PyRoddier");
}
