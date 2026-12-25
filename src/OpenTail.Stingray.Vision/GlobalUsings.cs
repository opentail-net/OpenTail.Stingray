global using System;
global using System.Collections.Generic;
global using System.IO;
global using System.Linq;
global using System.Threading;
global using System.Threading.Tasks;
global using OpenTail.Stingray.Core;
global using OpenTail.Stingray.Cpu;
global using System.Runtime.InteropServices;
global using System.Numerics.Tensors;
// Every plain Parallel loop keeps to the thread limit the user set.
global using Parallel = OpenTail.Stingray.Cpu.LimitedParallel;
