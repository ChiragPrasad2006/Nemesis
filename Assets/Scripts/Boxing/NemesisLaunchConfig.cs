using System;
using System.Globalization;

namespace Nemesis.Boxing
{
    /// <summary>
    /// Resolves server host, TCP port, and decision timeout from command-line
    /// arguments (``-nemesisHost``, ``-nemesisPort``, ``-nemesisTimeoutMs``) or
    /// ``NEMESIS_*`` environment variables, falling back to localhost defaults.
    /// </summary>
    public static class NemesisLaunchConfig
    {
        public static string Host
        {
            get
            {
                string cli = ReadArg("-nemesisHost");
                if (!string.IsNullOrEmpty(cli)) return cli;
                string env = Environment.GetEnvironmentVariable("NEMESIS_HOST");
                return !string.IsNullOrEmpty(env) ? env.Trim() : "127.0.0.1";
            }
        }

        public static int Port
        {
            get
            {
                int parsed;
                string cli = ReadArg("-nemesisPort");
                if (int.TryParse(cli, NumberStyles.Integer, CultureInfo.InvariantCulture, out parsed) && parsed > 0)
                    return parsed;
                string env = Environment.GetEnvironmentVariable("NEMESIS_PORT");
                if (int.TryParse(env, NumberStyles.Integer, CultureInfo.InvariantCulture, out parsed) && parsed > 0)
                    return parsed;
                return 5055;
            }
        }

        public static float DecisionTimeoutMs
        {
            get
            {
                float parsed;
                string cli = ReadArg("-nemesisTimeoutMs");
                if (float.TryParse(cli, NumberStyles.Float, CultureInfo.InvariantCulture, out parsed) && parsed >= 40f)
                    return parsed;
                string env = Environment.GetEnvironmentVariable("NEMESIS_TIMEOUT_MS");
                if (float.TryParse(env, NumberStyles.Float, CultureInfo.InvariantCulture, out parsed) && parsed >= 40f)
                    return parsed;
                return 220f;
            }
        }

        private static string ReadArg(string flag)
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (string.Equals(args[i], flag, StringComparison.OrdinalIgnoreCase))
                {
                    return args[i + 1];
                }
            }
            return null;
        }
    }
}
