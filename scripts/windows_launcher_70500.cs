// Windows .exe launcher for the pure self-play UCI engine.
// Chess GUIs (en Croissant etc.) want an executable; the engine itself runs
// in WSL where torch + the checkpoint already live. This shim spawns
// wsl.exe and pipes stdin/stdout through untouched (UCI is line-based).
// Compile: csc.exe /nologo /out:PureSelfPlay-70500.exe windows_launcher_70500.cs
using System;
using System.Diagnostics;
using System.IO;
using System.Threading;

class Launcher
{
    static void Pump(TextReader reader, TextWriter writer)
    {
        string line;
        while ((line = reader.ReadLine()) != null)
        {
            writer.WriteLine(line);
            writer.Flush();
        }
    }

    static int Main(string[] args)
    {
        string extra = args.Length > 0 ? " " + string.Join(" ", args) : "";
        string cmd =
            "exec ~/venv/bin/python " +
            "~/pure-self-play-chess-run/pure-self-play-chess/scripts/uci_engine.py " +
            "--checkpoint ~/pure-self-play-chess-run/pure-self-play-chess/checkpoints/grown4x64-fixed-v4/checkpoint-070500.pt " +
            "--sims 400" + extra;
        var psi = new ProcessStartInfo("wsl.exe", "-d Ubuntu -- bash -lc \"" + cmd + "\"")
        {
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            CreateNoWindow = true,
        };
        using (var proc = Process.Start(psi))
        {
            var toEngine = new Thread(() => Pump(Console.In, proc.StandardInput));
            var fromEngine = new Thread(() => Pump(proc.StandardOutput, Console.Out));
            var errors = new Thread(() => Pump(proc.StandardError, Console.Error));
            toEngine.IsBackground = true;
            fromEngine.IsBackground = true;
            errors.IsBackground = true;
            toEngine.Start();
            fromEngine.Start();
            errors.Start();
            proc.WaitForExit();
            fromEngine.Join(2000);
            return proc.ExitCode;
        }
    }
}
