mkdir -p ~/.streamlit/

cat > ~/.streamlit/credentials.toml << EOF
[general]
email = ""
EOF

cat > ~/.streamlit/config.toml << EOF
[server]
headless = true
enableCORS = false
port = $PORT
EOF
