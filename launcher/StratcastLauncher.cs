using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

namespace StratcastLauncher
{
    internal sealed class SplashForm : Form
    {
        private readonly Label _statusLabel;

        public SplashForm()
        {
            FormBorderStyle = FormBorderStyle.None;
            StartPosition = FormStartPosition.CenterScreen;
            ShowInTaskbar = true;
            TopMost = true;
            ClientSize = new Size(380, 118);
            BackColor = Color.FromArgb(20, 25, 32);
            ForeColor = Color.FromArgb(232, 237, 244);

            try
            {
                Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            }
            catch
            {
                // Ignore if icon unavailable
            }

            var borderPanel = new Panel
            {
                Dock = DockStyle.Fill,
                Padding = new Padding(18, 16, 18, 16),
                BackColor = Color.FromArgb(20, 25, 32)
            };
            borderPanel.Paint += delegate(object sender, PaintEventArgs e)
            {
                using (var pen = new Pen(Color.FromArgb(49, 60, 75), 1))
                {
                    e.Graphics.DrawRectangle(pen, 0, 0, borderPanel.Width - 1, borderPanel.Height - 1);
                }
            };

            var titleLabel = new Label
            {
                Text = "STRATCAST ALPHA",
                Font = new Font("Segoe UI", 11F, FontStyle.Bold),
                ForeColor = Color.FromArgb(76, 154, 255),
                AutoSize = true,
                Location = new Point(18, 18)
            };

            var subtitleLabel = new Label
            {
                Text = "CS2 Predictive Analytics & Tournament Simulator · v0.1",
                Font = new Font("Microsoft YaHei UI", 8.5F, FontStyle.Regular),
                ForeColor = Color.FromArgb(148, 163, 184),
                AutoSize = true,
                Location = new Point(18, 42)
            };

            _statusLabel = new Label
            {
                Text = "正在检查本地环境与数据库状态...",
                Font = new Font("Microsoft YaHei UI", 9F, FontStyle.Regular),
                ForeColor = Color.FromArgb(226, 232, 240),
                AutoSize = false,
                Size = new Size(340, 24),
                Location = new Point(18, 76)
            };

            borderPanel.Controls.Add(titleLabel);
            borderPanel.Controls.Add(subtitleLabel);
            borderPanel.Controls.Add(_statusLabel);
            Controls.Add(borderPanel);
        }

        public void SetStatus(string text)
        {
            if (IsDisposed) return;
            if (InvokeRequired)
            {
                BeginInvoke(new Action<string>(SetStatus), text);
                return;
            }
            _statusLabel.Text = text;
        }
    }

    internal static class Program
    {
        private const int BasePort = 8420;
        private const int MaxPortSpan = 20;

        [STAThread]
        private static int Main(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            bool noBrowser = false;
            bool stopMode = false;
            foreach (string arg in args)
            {
                if (string.Equals(arg, "--no-browser", StringComparison.OrdinalIgnoreCase))
                    noBrowser = true;
                else if (string.Equals(arg, "--stop", StringComparison.OrdinalIgnoreCase))
                    stopMode = true;
            }

            string rootDir = ResolveRootDirectory();
            string logsDir = Path.Combine(rootDir, "data", "logs");
            string runtimeFile = Path.Combine(rootDir, "data", "runtime", "server.json");
            Directory.CreateDirectory(logsDir);
            string launcherLogPath = Path.Combine(logsDir, "stratcast-launcher.log");
            string backendLogPath = Path.Combine(logsDir, "stratcast-backend.log");

            string mutexName = "Local\\StratcastLauncher_" + ComputeShortHash(rootDir);
            bool createdNew;
            using (var mutex = new Mutex(false, mutexName, out createdNew))
            {
                if (!mutex.WaitOne(TimeSpan.FromSeconds(8), false))
                {
                    WriteLog(launcherLogPath, "Another launcher startup is already in progress; exiting.");
                    return 0;
                }

                try
                {
                    if (stopMode)
                    {
                        return StopRunningInstance(runtimeFile, launcherLogPath);
                    }

                    // 1. Check if Stratcast is already running (via runtime metadata or loopback scan)
                    int runningPort = FindHealthyStratcastPort(runtimeFile);
                    if (runningPort > 0)
                    {
                        string existingUrl = string.Format("http://127.0.0.1:{0}", runningPort);
                        WriteLog(launcherLogPath, "Reusing running Stratcast instance at " + existingUrl);
                        if (!noBrowser)
                        {
                            OpenUrl(existingUrl);
                        }
                        return 0;
                    }

                    // Clean stale server.json if previous process died unexpectedly
                    CleanupStaleRuntimeFile(runtimeFile);

                    // 2. Preflight checks (never reinstall or rebuild on normal daily launch)
                    string pythonExe = FindVirtualEnvPython(rootDir);
                    string distIndex = Path.Combine(rootDir, "web", "dist", "index.html");
                    string defaultConfig = Path.Combine(rootDir, "configs", "default.yaml");
                    string setupScript = Path.Combine(rootDir, "scripts", "setup_env.bat");

                    if (string.IsNullOrEmpty(pythonExe) || !File.Exists(distIndex) || !File.Exists(defaultConfig))
                    {
                        var missing = new StringBuilder();
                        if (string.IsNullOrEmpty(pythonExe))
                            missing.AppendLine("• 未找到本地 Python 虚拟环境 (.venv\\Scripts\\python.exe)");
                        if (!File.Exists(distIndex))
                            missing.AppendLine("• 未找到已构建的前端静态资源 (web\\dist\\index.html)");
                        if (!File.Exists(defaultConfig))
                            missing.AppendLine("• 未找到默认配置文件 (configs\\default.yaml)");

                        WriteLog(launcherLogPath, "Preflight failed:\n" + missing.ToString());
                        if (!noBrowser)
                        {
                            PromptSetupIfMissing(missing.ToString(), setupScript);
                        }
                        return 1;
                    }

                    // 3. Find first free local port starting from 8420
                    int chosenPort = FindFirstFreePort(BasePort, BasePort + MaxPortSpan);
                    if (chosenPort <= 0)
                    {
                        if (!noBrowser)
                        {
                            ShowErrorDialog(
                                "无法启动 Stratcast：本地回环端口 8420–8440 均已被其他程序占用。\n\n请释放其中任一端口后重试。",
                                logsDir,
                                null
                            );
                        }
                        return 1;
                    }

                    // 4. Launch backend quietly with UTF-8 log file
                    return LaunchAndWait(
                        rootDir,
                        pythonExe,
                        chosenPort,
                        noBrowser,
                        launcherLogPath,
                        backendLogPath,
                        logsDir
                    );
                }
                catch (Exception ex)
                {
                    WriteLog(launcherLogPath, "Unhandled launcher error: " + ex);
                    if (!noBrowser)
                    {
                        ShowErrorDialog("启动 Stratcast 时发生未预期错误：\n\n" + ex.Message, logsDir, backendLogPath);
                    }
                    return 1;
                }
            }
        }

        private static string ResolveRootDirectory()
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/');
            if (File.Exists(Path.Combine(exeDir, "pyproject.toml")))
                return exeDir;
            DirectoryInfo parent = Directory.GetParent(exeDir);
            if (parent != null && File.Exists(Path.Combine(parent.FullName, "pyproject.toml")))
                return parent.FullName;
            return exeDir;
        }

        private static string FindVirtualEnvPython(string rootDir)
        {
            string py = Path.Combine(rootDir, ".venv", "Scripts", "python.exe");
            if (File.Exists(py)) return py;
            string pyw = Path.Combine(rootDir, ".venv", "Scripts", "pythonw.exe");
            if (File.Exists(pyw)) return pyw;
            return null;
        }

        private static int FindHealthyStratcastPort(string runtimeFile)
        {
            if (File.Exists(runtimeFile))
            {
                try
                {
                    string json = File.ReadAllText(runtimeFile, Encoding.UTF8);
                    int pid = ExtractIntField(json, "pid");
                    int port = ExtractIntField(json, "port");
                    if (port > 0 && IsProcessAlive(pid) && IsStratcastHealthy(port))
                    {
                        return port;
                    }
                }
                catch
                {
                    // Ignore malformed runtime file
                }
            }

            for (int p = BasePort; p <= BasePort + MaxPortSpan; p++)
            {
                if (IsPortListening(p) && IsStratcastHealthy(p))
                {
                    return p;
                }
            }
            return -1;
        }

        private static int StopRunningInstance(string runtimeFile, string launcherLogPath)
        {
            int port = FindHealthyStratcastPort(runtimeFile);
            if (port <= 0)
            {
                WriteLog(launcherLogPath, "--stop requested, but no running Stratcast instance found.");
                return 0;
            }

            try
            {
                var req = (HttpWebRequest)WebRequest.Create(string.Format("http://127.0.0.1:{0}/api/v1/shutdown", port));
                req.Proxy = null;
                req.Method = "POST";
                req.Timeout = 2000;
                req.ContentLength = 0;
                using (req.GetResponse()) { }
                WriteLog(launcherLogPath, string.Format("Sent shutdown signal to 127.0.0.1:{0}", port));
                return 0;
            }
            catch (Exception ex)
            {
                WriteLog(launcherLogPath, "Failed to stop Stratcast instance: " + ex.Message);
                return 1;
            }
        }

        private static void CleanupStaleRuntimeFile(string runtimeFile)
        {
            if (!File.Exists(runtimeFile)) return;
            try
            {
                string json = File.ReadAllText(runtimeFile, Encoding.UTF8);
                int pid = ExtractIntField(json, "pid");
                if (pid <= 0 || !IsProcessAlive(pid))
                {
                    File.Delete(runtimeFile);
                }
            }
            catch
            {
                // Ignore cleanup failure
            }
        }

        private static int LaunchAndWait(
            string rootDir,
            string pythonExe,
            int port,
            bool noBrowser,
            string launcherLogPath,
            string backendLogPath,
            string logsDir
        )
        {
            SplashForm splash = new SplashForm();
            if (!noBrowser)
            {
                splash.Show();
                Application.DoEvents();
            }

            try
            {
                string stratcastExe = Path.Combine(rootDir, ".venv", "Scripts", "stratcast.exe");
                string targetExe = File.Exists(stratcastExe) ? stratcastExe : pythonExe;
                string targetArgs = File.Exists(stratcastExe)
                    ? string.Format("ui --port {0} --no-browser --log-file \"{1}\"", port, backendLogPath)
                    : string.Format("-m stratcast.cli.app ui --port {0} --no-browser --log-file \"{1}\"", port, backendLogPath);

                var psi = new ProcessStartInfo
                {
                    FileName = targetExe,
                    Arguments = targetArgs,
                    WorkingDirectory = rootDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    WindowStyle = ProcessWindowStyle.Hidden
                };
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                psi.EnvironmentVariables["PYTHONUTF8"] = "1";
                psi.EnvironmentVariables["NO_PROXY"] = "127.0.0.1,localhost";
                psi.EnvironmentVariables["no_proxy"] = "127.0.0.1,localhost";

                WriteLog(launcherLogPath, string.Format("Launching backend on 127.0.0.1:{0} using {1}", port, targetExe));
                splash.SetStatus(string.Format("正在启动本地服务 (127.0.0.1:{0})...", port));

                Process proc = new Process();
                proc.StartInfo = psi;

                if (!proc.Start())
                {
                    splash.Close();
                    if (!noBrowser) ShowErrorDialog("无法启动 Python 后端进程。", logsDir, backendLogPath);
                    return 1;
                }

                string targetUrl = string.Format("http://127.0.0.1:{0}", port);
                DateTime deadline = DateTime.UtcNow.AddSeconds(30);
                while (DateTime.UtcNow < deadline)
                {
                    if (proc.HasExited)
                    {
                        splash.Close();
                        string msg = string.Format("Stratcast 后端服务意外退出（退出码 {0}）。请检查数据库是否被占用或依赖是否完整。", proc.ExitCode);
                        WriteLog(launcherLogPath, msg);
                        if (!noBrowser) ShowErrorDialog(msg, logsDir, backendLogPath);
                        return 1;
                    }

                    if (IsStratcastHealthy(port))
                    {
                        WriteLog(launcherLogPath, "Health check passed at " + targetUrl);
                        if (!noBrowser)
                        {
                            splash.SetStatus("服务已就绪，正在打开工作台...");
                            Application.DoEvents();
                            OpenUrl(targetUrl);
                        }
                        splash.Close();
                        return 0;
                    }

                    Application.DoEvents();
                    Thread.Sleep(200);
                }

                splash.Close();
                string timeoutMsg = "Stratcast 本地服务在 30 秒内未完成健康检查（可能受初次 Numba/模型编译或数据库锁影响）。";
                WriteLog(launcherLogPath, timeoutMsg);
                if (!noBrowser) ShowErrorDialog(timeoutMsg, logsDir, backendLogPath);
                return 1;
            }
            finally
            {
                if (!splash.IsDisposed) splash.Close();
            }
        }

        private static int FindFirstFreePort(int startPort, int endPort)
        {
            for (int port = startPort; port <= endPort; port++)
            {
                if (!IsPortListening(port))
                    return port;
            }
            return -1;
        }

        private static bool IsPortListening(int port)
        {
            try
            {
                IPEndPoint[] listeners = IPGlobalProperties.GetIPGlobalProperties().GetActiveTcpListeners();
                foreach (IPEndPoint ep in listeners)
                {
                    if (ep.Port == port)
                    {
                        return true;
                    }
                }
            }
            catch
            {
                // Fallback to socket bind probe
            }

            try
            {
                var probe = new TcpListener(IPAddress.Loopback, port);
                probe.Server.ExclusiveAddressUse = true;
                probe.Start();
                probe.Stop();
                return false;
            }
            catch
            {
                return true;
            }
        }

        private static bool IsStratcastHealthy(int port)
        {
            try
            {
                var req = (HttpWebRequest)WebRequest.Create(string.Format("http://127.0.0.1:{0}/api/v1/health", port));
                req.Proxy = null;
                req.Method = "GET";
                req.Timeout = 800;
                req.ReadWriteTimeout = 800;
                using (var resp = (HttpWebResponse)req.GetResponse())
                {
                    if (resp.StatusCode != HttpStatusCode.OK) return false;
                    using (var sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                    {
                        string body = sr.ReadToEnd();
                        return body.Contains("\"command\"")
                            && body.Contains("\"doctor\"")
                            && Regex.IsMatch(body, "\"ok\"\\s*:\\s*true");
                    }
                }
            }
            catch
            {
                return false;
            }
        }

        private static bool IsProcessAlive(int pid)
        {
            if (pid <= 0) return false;
            try
            {
                Process p = Process.GetProcessById(pid);
                return !p.HasExited;
            }
            catch
            {
                return false;
            }
        }

        private static int ExtractIntField(string json, string field)
        {
            Match m = Regex.Match(json, string.Format("\"{0}\"\\s*:\\s*(\\d+)", field));
            int val;
            if (m.Success && int.TryParse(m.Groups[1].Value, out val))
                return val;
            return -1;
        }

        private static string ComputeShortHash(string input)
        {
            using (SHA256 sha = SHA256.Create())
            {
                byte[] bytes = sha.ComputeHash(Encoding.UTF8.GetBytes(input.ToLowerInvariant()));
                var sb = new StringBuilder(12);
                for (int i = 0; i < 6; i++)
                    sb.Append(bytes[i].ToString("x2"));
                return sb.ToString();
            }
        }

        private static void OpenUrl(string url)
        {
            Process.Start(new ProcessStartInfo
            {
                FileName = url,
                UseShellExecute = true
            });
        }

        private static void PromptSetupIfMissing(string missingSummary, string setupScript)
        {
            if (File.Exists(setupScript))
            {
                DialogResult res = MessageBox.Show(
                    "Stratcast 尚未完成首次初始化，缺少以下运行组件：\n\n" +
                    missingSummary +
                    "\n是否立即运行环境初始化脚本 (scripts\\setup_env.bat)？",
                    "Stratcast 首次运行引导",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Information
                );
                if (res == DialogResult.Yes)
                {
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = setupScript,
                        WorkingDirectory = Path.GetDirectoryName(setupScript),
                        UseShellExecute = true
                    });
                }
            }
            else
            {
                MessageBox.Show(
                    "Stratcast 运行环境不完整：\n\n" + missingSummary,
                    "Stratcast 启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
            }
        }

        private static void ShowErrorDialog(string message, string logsDir, string backendLogPath)
        {
            var full = new StringBuilder(message);
            if (!string.IsNullOrEmpty(backendLogPath) && File.Exists(backendLogPath))
            {
                try
                {
                    string[] lines = File.ReadAllLines(backendLogPath, Encoding.UTF8);
                    int start = Math.Max(0, lines.Length - 12);
                    if (lines.Length > 0)
                    {
                        full.AppendLine();
                        full.AppendLine();
                        full.AppendLine("最近日志摘要：");
                        for (int i = start; i < lines.Length; i++)
                            full.AppendLine(lines[i]);
                    }
                }
                catch
                {
                    // Ignore log read failure
                }
            }

            full.AppendLine();
            full.AppendLine("是否打开日志目录以查看完整诊断信息？");
            DialogResult res = MessageBox.Show(
                full.ToString(),
                "Stratcast 启动诊断",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Error
            );
            if (res == DialogResult.Yes && Directory.Exists(logsDir))
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = logsDir,
                    UseShellExecute = true
                });
            }
        }

        private static void WriteLog(string logPath, string line)
        {
            try
            {
                string stamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
                File.AppendAllText(logPath, string.Format("[{0}] {1}{2}", stamp, line, Environment.NewLine), Encoding.UTF8);
            }
            catch
            {
                // Ignore log write failure
            }
        }
    }
}
