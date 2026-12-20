import configparser
import unittest
from start import normalize_database_url, auth_config_text, allowed_hosts, server_command


class StartupTests(unittest.TestCase):
    def test_normalizes_postgres_drivers(self):
        for scheme in ("postgres", "postgresql", "postgresql+psycopg2", "postgresql+psycopg"):
            uri = scheme + "://u:p%40x@host/db?sslmode=require"
            self.assertEqual(normalize_database_url(uri), "postgresql+psycopg://u:p%40x@host/db?sslmode=require")

    def test_percent_escape_round_trip(self):
        uri = "postgresql+psycopg://u:abc%40def@server/db?sslmode=require"
        parser = configparser.ConfigParser()
        parser.read_string(auth_config_text(uri))
        self.assertEqual(parser["mlflow"]["database_uri"], uri)
        self.assertEqual(parser["mlflow"]["default_permission"], "NO_PERMISSIONS")

    def test_local_and_render_hosts(self):
        env = {"RENDER_EXTERNAL_HOSTNAME": "mlflow.example.onrender.com",
               "MLFLOW_SERVER_ALLOWED_HOSTS": "mlflow.example.com,localhost"}
        self.assertEqual(allowed_hosts(env), "localhost,127.0.0.1,mlflow.example.onrender.com,mlflow.example.com")

    def test_no_wildcard(self):
        with self.assertRaises(ValueError):
            allowed_hosts({"MLFLOW_SERVER_ALLOWED_HOSTS": "*"})

    def test_command(self):
        uri = "postgresql+psycopg://user:pass@host/database"
        cmd = server_command({"ARTIFACT_URI":"s3://tracerag", "PORT":"12345"}, uri)
        self.assertEqual(cmd[cmd.index("--port")+1], "12345")
        self.assertEqual(cmd[cmd.index("--app-name")+1], "basic-auth")
        self.assertEqual(cmd[cmd.index("--workers")+1], "1")
        self.assertEqual(cmd[cmd.index("--backend-store-uri")+1], uri)
        self.assertEqual(cmd[cmd.index("--artifacts-destination")+1], "s3://tracerag")
        self.assertIn("--serve-artifacts", cmd)


if __name__ == "__main__":
    unittest.main()
