use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

use g2m_gateway::config::GatewayConfig;
use g2m_gateway::{build_router, AppState};

fn parse_config_path() -> PathBuf {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--config" && i + 1 < args.len() {
            return PathBuf::from(&args[i + 1]);
        }
        if let Some(p) = args[i].strip_prefix("--config=") {
            return PathBuf::from(p);
        }
        i += 1;
    }
    if let Ok(p) = std::env::var("G2M_GATEWAY_CONFIG") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    PathBuf::from("config/gateway.example.toml")
}

async fn shutdown_signal(state: Arc<AppState>, shutdown_tx: tokio::sync::watch::Sender<bool>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }

    tracing::info!("shutdown signal received; entering draining mode");
    state.set_draining(true);
    let _ = shutdown_tx.send(true);
    tokio::time::sleep(Duration::from_millis(
        state.config.server.shutdown_grace_ms.min(500),
    ))
    .await;
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .json()
        .init();

    let cfg_path = parse_config_path();
    let cfg = GatewayConfig::load_from_path(&cfg_path)?;
    let listen_addr = cfg.server.listen_addr.clone();
    let backend_count = cfg.backends.len();
    let state = AppState::from_config(cfg)?;

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    state.registry.spawn_poller(shutdown_rx);

    let listener = TcpListener::bind(&listen_addr).await?;
    tracing::info!(
        listen_addr = %listen_addr,
        backends = backend_count,
        "g2m-gateway started"
    );

    let app = build_router(Arc::clone(&state));
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal(state, shutdown_tx))
        .await?;
    Ok(())
}
