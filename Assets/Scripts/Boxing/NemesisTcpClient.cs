// Non-blocking newline-delimited JSON client for the local AI server.
// All socket I/O runs on a background thread; the Unity main thread only reads
// finished responses from a concurrent queue.
using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

namespace Nemesis.Boxing
{
    [Serializable]
    public class StepRequest
    {
        public string cmd;
        public string prev_blue_act;
        public string[] obs;
        public string red_stam;
        public float temperature;
    }

    [Serializable]
    public class ResetRequest
    {
        public string cmd;
        public string red_style;
    }

    [Serializable]
    public class HealthRequest
    {
        public string cmd;
    }

    [Serializable]
    public class AdaptRequest
    {
        public string cmd;
        public string bout_path;
    }

    [Serializable]
    public class ServerResponse
    {
        public bool ok;
        public string action;
        public int action_id;
        public float latency_ms;
        public int ctx_len;
        public string error;
        public string red_style;
        public int[] masked;
        public bool pong;
        // Phase 5: adaptation result fields.
        public bool loaded;
        public string model_path;
        public float warmup_ms;
        public int version;
        public int turns_relabeled;
        public int turns_total;
        public float total_s;
    }

    public class ServerReply
    {
        public int seq;
        public string json;
        public double rttMs;
        public bool transportError;
        public string error;
    }

    public class NemesisTcpClient : MonoBehaviour
    {
        public string host = "127.0.0.1";
        public int port = 5055;
        public bool autoConnect = true;
        public float receiveTimeoutSeconds = 2f;

        private readonly ConcurrentQueue<string> _outbox = new ConcurrentQueue<string>();
        private readonly ConcurrentQueue<ServerReply> _inbox = new ConcurrentQueue<ServerReply>();
        private readonly ConcurrentQueue<ServerReply> _adaptInbox = new ConcurrentQueue<ServerReply>();
        private volatile bool _adaptRunning;
        private TcpClient _client;
        private NetworkStream _stream;
        private StreamWriter _writer;
        private StreamReader _reader;
        private Thread _worker;
        private volatile bool _running;
        private volatile bool _connected;
        private volatile string _lastError;
        private int _seq;

        public bool IsConnected { get { return _connected; } }
        public string LastError { get { return _lastError; } }
        public float LastRttMs { get; private set; }
        public int CtxLen { get; private set; }
        public string LastRedAction { get; private set; }

        private void Awake()
        {
            host = NemesisLaunchConfig.Host;
            port = NemesisLaunchConfig.Port;
        }

        private void Start()
        {
            if (autoConnect) Connect();
        }

        public void Connect()
        {
            if (_running) return;
            _running = true;
            _worker = new Thread(WorkerLoop);
            _worker.IsBackground = true;
            _worker.Name = "NemesisTcpClient";
            _worker.Start();
        }

        public void Disconnect()
        {
            _running = false;
            CloseSocket();
            _connected = false;
        }

        private void OnDestroy()
        {
            Disconnect();
        }

        private void OnApplicationQuit()
        {
            Disconnect();
        }

        private void CloseSocket()
        {
            try
            {
                if (_writer != null) _writer.Dispose();
                if (_reader != null) _reader.Dispose();
                if (_stream != null) _stream.Dispose();
                if (_client != null) _client.Close();
            }
            catch (Exception)
            {
                // closing a broken socket is best effort
            }
            _writer = null;
            _reader = null;
            _stream = null;
            _client = null;
        }

        private bool EnsureConnected()
        {
            if (_connected && _client != null && _client.Connected) return true;
            CloseSocket();
            try
            {
                _client = new TcpClient();
                _client.NoDelay = true;
                _client.ReceiveTimeout = Mathf.Max(100, (int)(receiveTimeoutSeconds * 1000f));
                _client.Connect(host, port);
                _stream = _client.GetStream();
                _writer = new StreamWriter(_stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
                _reader = new StreamReader(_stream, Encoding.UTF8);
                _connected = true;
                _lastError = null;
                return true;
            }
            catch (Exception exc)
            {
                _connected = false;
                _lastError = exc.Message;
                CloseSocket();
                return false;
            }
        }

        private void WorkerLoop()
        {
            while (_running)
            {
                string line;
                if (!_outbox.TryDequeue(out line))
                {
                    Thread.Sleep(1);
                    continue;
                }

                int seq = 0;
                int sep = line.IndexOf('|');
                if (sep > 0)
                {
                    int.TryParse(line.Substring(0, sep), out seq);
                    line = line.Substring(sep + 1);
                }

                if (!EnsureConnected())
                {
                    _inbox.Enqueue(new ServerReply
                    {
                        seq = seq, transportError = true, error = _lastError ?? "not connected",
                    });
                    continue;
                }

                double t0 = DateTime.UtcNow.Ticks / (double)TimeSpan.TicksPerMillisecond;
                try
                {
                    _writer.WriteLine(line);
                    _writer.Flush();
                    string response = _reader.ReadLine();
                    double rtt = DateTime.UtcNow.Ticks / (double)TimeSpan.TicksPerMillisecond - t0;
                    if (response == null)
                    {
                        throw new IOException("server closed the connection");
                    }
                    _inbox.Enqueue(new ServerReply { seq = seq, json = response, rttMs = rtt });
                }
                catch (Exception exc)
                {
                    _connected = false;
                    _lastError = exc.Message;
                    CloseSocket();
                    _inbox.Enqueue(new ServerReply { seq = seq, transportError = true, error = exc.Message, rttMs = 0 });
                }
            }
        }

        private int Send(string json)
        {
            int seq = Interlocked.Increment(ref _seq);
            _outbox.Enqueue(seq + "|" + json);
            return seq;
        }

        public int SendHealth()
        {
            return Send(JsonUtility.ToJson(new HealthRequest { cmd = "health" }));
        }

        public int SendReset(string redStyle)
        {
            CtxLen = 0;
            return Send(JsonUtility.ToJson(new ResetRequest { cmd = "reset", red_style = redStyle }));
        }

        public int SendStep(string prevBlueAct, string[] obs, string redStamina, float temperature)
        {
            if (obs == null || obs.Length != 7)
            {
                Debug.LogError("SendStep needs exactly 7 observation tokens");
                return -1;
            }
            var request = new StepRequest
            {
                cmd = "step",
                prev_blue_act = prevBlueAct,
                obs = obs,
                red_stam = redStamina,
                temperature = temperature,
            };
            return Send(JsonUtility.ToJson(request));
        }

        /// <summary>
        /// Start a post-battle adaptation on a dedicated background connection.
        ///
        /// The adaptation (relabel -> QLoRA -> merge -> Q4_K_M export -> reload)
        /// takes minutes, so it runs on its own socket: the fight channel stays
        /// free and the Unity main thread never blocks. The server answers
        /// {"ok": false, "error": "adapting"} to any step request that arrives
        /// while the model is being swapped.
        /// </summary>
        public bool SendAdapt(string boutPath)
        {
            if (string.IsNullOrEmpty(boutPath))
            {
                Debug.LogError("SendAdapt needs a bout path");
                return false;
            }
            if (_adaptRunning)
            {
                Debug.LogWarning("an adaptation is already running");
                return false;
            }
            _adaptRunning = true;
            var request = JsonUtility.ToJson(new AdaptRequest { cmd = "adapt", bout_path = boutPath });
            var worker = new Thread(() => RunAdapt(request));
            worker.IsBackground = true;
            worker.Name = "NemesisAdaptClient";
            worker.Start();
            return true;
        }

        private void RunAdapt(string requestJson)
        {
            ServerReply reply;
            try
            {
                using (var client = new TcpClient())
                {
                    client.NoDelay = true;
                    // The adaptation can run for many minutes.
                    client.ReceiveTimeout = 30 * 60 * 1000;
                    client.SendTimeout = 30 * 60 * 1000;
                    client.Connect(host, port);
                    using (var stream = client.GetStream())
                    using (var writer = new StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" })
                    using (var reader = new StreamReader(stream, Encoding.UTF8))
                    {
                        double t0 = DateTime.UtcNow.Ticks / (double)TimeSpan.TicksPerMillisecond;
                        writer.WriteLine(requestJson);
                        writer.Flush();
                        string response = reader.ReadLine();
                        double rtt = DateTime.UtcNow.Ticks / (double)TimeSpan.TicksPerMillisecond - t0;
                        if (response == null)
                        {
                            throw new IOException("server closed the connection during adaptation");
                        }
                        reply = new ServerReply { seq = -1, json = response, rttMs = rtt };
                    }
                }
            }
            catch (Exception exc)
            {
                reply = new ServerReply { seq = -1, transportError = true, error = exc.Message };
            }
            finally
            {
                _adaptRunning = false;
            }
            _adaptInbox.Enqueue(reply);
        }

        /// <summary>Poll the adaptation result from the Unity main thread.</summary>
        public bool TryReadAdapt(out ServerReply reply)
        {
            if (_adaptInbox.TryDequeue(out reply))
            {
                return true;
            }
            reply = null;
            return false;
        }

        public bool AdaptRunning { get { return _adaptRunning; } }

        // Called from the Unity main thread only.
        public bool TryRead(out ServerReply reply)
        {
            if (_inbox.TryDequeue(out reply))
            {
                LastRttMs = (float)reply.rttMs;
                if (!reply.transportError && !string.IsNullOrEmpty(reply.json))
                {
                    var parsed = JsonUtility.FromJson<ServerResponse>(reply.json);
                    if (parsed != null)
                    {
                        if (parsed.ctx_len > 0) CtxLen = parsed.ctx_len;
                        if (parsed.ok && !string.IsNullOrEmpty(parsed.action))
                        {
                            LastRedAction = parsed.action;
                        }
                    }
                }
                return true;
            }
            reply = null;
            return false;
        }

        public static ServerResponse Parse(string json)
        {
            return JsonUtility.FromJson<ServerResponse>(json);
        }
    }
}
