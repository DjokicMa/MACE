#!/usr/bin/env python3
"""
Setup script for MACE (Mendoza Automated CRYSTAL Engine)
Configures environment after cloning the repository

Developed by: Marcus Djokic (Primary Developer)
Contributors: Daniel Maldonado Lopez, Brandon Lewis, William Comaskey
Advisor: Prof. Jose Luis Mendoza-Cortes
Institution: Michigan State University, Mendoza Group
"""

import os
import sys
import shutil
import subprocess
import tempfile
from pathlib import Path
import platform
import argparse

# no ":" at the end when PYTHONPATH was empty: Python reads an empty entry as the folder it is started in
PYTHONPATH_LINE = 'export PYTHONPATH="$MACE_HOME${PYTHONPATH:+:$PYTHONPATH}"'
OLD_PYTHONPATH_LINE = 'export PYTHONPATH="$MACE_HOME:$PYTHONPATH"'

class MACESetup:
    def __init__(self, shell=None):
        # Detect repository location
        self.script_dir = Path(__file__).resolve().parent
        self.repo_root = self.script_dir
        
        # Verify we're in the correct location by checking for key files
        required_files = [
            self.repo_root / 'mace' / 'enhanced_queue_manager.py',
            self.repo_root / 'Crystal_d12' / 'NewCifToD12.py',
            self.repo_root / 'Crystal_d3' / 'CRYSTALOptToD3.py',
            self.repo_root / 'mace_cli'
        ]
        
        missing_files = [f for f in required_files if not f.exists()]
        if missing_files:
            print("Error: This script must be run from the MACE repository root")
            print("Missing required files:")
            for f in missing_files:
                print(f"  - {f.relative_to(self.repo_root) if f.is_relative_to(self.repo_root) else f}")
            sys.exit(1)
        
        self.shell = shell if shell else self.detect_shell()
        self.shell_rc = self.get_shell_rc()
        
    def detect_shell(self):
        """Detect user's shell or ask interactively"""
        # First try to detect from environment
        detected_shell = os.environ.get('SHELL', '/bin/bash')
        detected_name = Path(detected_shell).name
        
        # Ask user to confirm or choose
        print(f"\nDetected shell: {detected_name}")
        print("Which shell configuration would you like to update?")
        print("1) zsh (.zshrc)")
        print("2) bash (.bashrc)")
        print("3) both")
        print(f"4) use detected ({detected_name})")
        
        while True:
            choice = input("\nEnter choice (1-4) [4]: ").strip() or '4'
            
            if choice == '1':
                return 'zsh'
            elif choice == '2':
                return 'bash'
            elif choice == '3':
                return 'both'
            elif choice == '4':
                return detected_name
            else:
                print("Invalid choice. Please enter 1-4.")
    
    def get_shell_rc(self):
        """Get shell configuration file(s)"""
        home = Path.home()
        
        if self.shell == 'both':
            # Return both config files
            files = []
            files.append(home / '.zshrc')
            if platform.system() == 'Darwin' and (home / '.bash_profile').exists():
                files.append(home / '.bash_profile')
            else:
                files.append(home / '.bashrc')
            return files
        elif self.shell == 'zsh':
            return home / '.zshrc'
        elif self.shell == 'bash':
            # Check for .bashrc vs .bash_profile on macOS
            if platform.system() == 'Darwin':
                if (home / '.bash_profile').exists():
                    return home / '.bash_profile'
            return home / '.bashrc'
        else:
            print(f"Warning: Unknown shell '{self.shell}', assuming bash")
            return home / '.bashrc'
    
    def check_existing_setup(self):
        """Check if MACE_HOME is already set"""
        current = os.environ.get('MACE_HOME')
        if current:
            print(f"\n⚠️  MACE_HOME is already set to: {current}")
            if current != str(self.repo_root):
                print(f"   This differs from current location: {self.repo_root}")
                response = input("\nUpdate to new location? [y/N]: ")
                return response.lower() == 'y'
            else:
                print("   ✓ Already pointing to this repository")
                return False
        return True
    
    def repair_pythonpath_line(self):
        """Replace the PYTHONPATH line an earlier setup wrote. With PYTHONPATH empty it ended in ":", so Python
        loaded files of the folder it was started in. Nothing else in the file changes."""
        for shell_file in self.shell_rc if isinstance(self.shell_rc, list) else [self.shell_rc]:
            if not shell_file.is_file():
                continue
            with open(shell_file, encoding='utf-8', errors='surrogateescape', newline='') as f:
                lines = f.read().splitlines(keepends=True)
            fixed = [PYTHONPATH_LINE + ln[len(OLD_PYTHONPATH_LINE):] if ln.rstrip('\r\n') == OLD_PYTHONPATH_LINE else ln
                     for ln in lines]
            if fixed == lines:
                continue
            # a whole new file takes the old one's place, so a failed write (a full quota) leaves the old one as it is
            target, new = shell_file.resolve(), None
            try:
                with tempfile.NamedTemporaryFile('w', dir=target.parent, prefix=target.name + '.mace-', delete=False,
                                                 encoding='utf-8', errors='surrogateescape', newline='') as f:
                    new = f.name
                    f.writelines(fixed)
                    f.flush()
                    os.fsync(f.fileno())
                shutil.copymode(target, new)
                os.replace(new, target)
            except OSError as exc:
                if new is not None and os.path.exists(new):
                    os.unlink(new)
                print(f"\n⚠  Could not change {shell_file} ({exc.strerror}). Change this line in it yourself:")
                print(f"  {OLD_PYTHONPATH_LINE}\n  to\n  {PYTHONPATH_LINE}")
                continue
            print(f"\n✓ Corrected the PYTHONPATH line in {shell_file}; open a new terminal to use it")

    def update_shell_config(self, add_to_path=True):
        """Update shell configuration file(s)"""
        # The user's shell rc gets the ABSOLUTE repo path (self-locating
        # $BASH_SOURCE would resolve to the rc file's own directory there).
        export_line = f'export MACE_HOME="{self.repo_root}"'
        pythonpath_line = PYTHONPATH_LINE
        # Add all script directories to PATH
        # Using new structure - reorganized paths
        path_lines = [
            'export PATH="$MACE_HOME:$PATH"',  # Add root for mace.py and mace_cli
            'export PATH="$MACE_HOME/mace/submission:$PATH"',
            'export PATH="$MACE_HOME/mace/queue:$PATH"',
            'export PATH="$MACE_HOME/mace/database:$PATH"',
            'export PATH="$MACE_HOME/mace/recovery:$PATH"',
            'export PATH="$MACE_HOME/mace/utils:$PATH"',
            'export PATH="$MACE_HOME/Crystal_d12:$PATH"',
            'export PATH="$MACE_HOME/Crystal_d3:$PATH"',
            # Legacy paths for scripts not yet migrated
            'export PATH="$MACE_HOME/code/Check_Scripts:$PATH"',
            'export PATH="$MACE_HOME/code/Post_Processing_Scripts:$PATH"',
            'export PATH="$MACE_HOME/code/Band_Alignment:$PATH"'
        ]
        
        # Create alias for mace command
        alias_line = 'alias mace="mace_cli"'
        
        # Handle multiple shell configs
        shell_files = self.shell_rc if isinstance(self.shell_rc, list) else [self.shell_rc]
        updated_any = False
        
        for shell_file in shell_files:
            # Read existing config
            if shell_file.exists():
                with open(shell_file, 'r') as f:
                    content = f.read()
            else:
                content = ""
            
            # Check if already configured
            lines_to_add = []
            
            if export_line not in content:
                lines_to_add.append(export_line)
            
            # Add PYTHONPATH
            if pythonpath_line not in content:
                lines_to_add.append(pythonpath_line)
            
            if add_to_path:
                for path_line in path_lines:
                    if path_line not in content:
                        lines_to_add.append(path_line)
                
                # Add alias for mace command
                if alias_line not in content:
                    lines_to_add.append(alias_line)
            
            if not lines_to_add:
                print(f"\n✓ {shell_file.name} already configured")
                continue
            
            # Add configuration
            with open(shell_file, 'a') as f:
                f.write("\n# MACE (Mendoza Automated CRYSTAL Engine) Configuration\n")
                for line in lines_to_add:
                    f.write(f"{line}\n")
            
            print(f"\n✓ Updated {shell_file.name} with:")
            for line in lines_to_add:
                print(f"  {line}")
            
            updated_any = True
        
        return updated_any
    
    def create_activation_script(self):
        """Create an activation script for temporary use"""
        activate_path = self.repo_root / 'activate_mace.sh'
        
        content = f'''#!/bin/bash
# MACE (Mendoza Automated CRYSTAL Engine) Activation Script
# Source this file to temporarily set up MACE environment
#
# Developed by: Marcus Djokic (Primary Developer)
# Contributors: Daniel Maldonado Lopez, Brandon Lewis, William Comaskey
# Mendoza Group, Michigan State University

# Self-locating: MACE_HOME is wherever this script lives (works from any
# clone without running setup_mace.py; bash and zsh both supported).
export MACE_HOME="$(cd "$(dirname "${{BASH_SOURCE[0]:-$0}}")" && pwd)"

# Add MACE scripts to PATH - using reorganized structure
export PATH="$MACE_HOME:$PATH"  # For mace.py and mace_cli
export PATH="$MACE_HOME/mace/submission:$PATH"
export PATH="$MACE_HOME/mace/queue:$PATH"
export PATH="$MACE_HOME/mace/database:$PATH"
export PATH="$MACE_HOME/mace/recovery:$PATH"
export PATH="$MACE_HOME/mace/utils:$PATH"
export PATH="$MACE_HOME/Crystal_d12:$PATH"
export PATH="$MACE_HOME/Crystal_d3:$PATH"

# Legacy paths for scripts not yet migrated
export PATH="$MACE_HOME/code/Check_Scripts:$PATH"
export PATH="$MACE_HOME/code/Post_Processing_Scripts:$PATH"
export PATH="$MACE_HOME/code/Band_Alignment:$PATH"

# Add convenient alias
alias mace="mace_cli"

echo "MACE (Mendoza Automated CRYSTAL Engine) environment activated!"
echo "  MACE_HOME: $MACE_HOME"
echo "  Added to PATH:"
echo "    - mace/ (MACE core modules)"
echo "    - Crystal_d12 (D12 creation tools)"
echo "    - Crystal_d3 (D3 creation tools)"
echo "    - Legacy scripts (Check, Plotting, Post-Processing)"
'''
        
        with open(activate_path, 'w') as f:
            f.write(content)
        
        activate_path.chmod(0o755)
        print(f"\n✓ Created activation script: {activate_path}")
        print("  Use: source activate_mace.sh")
    
    def update_slurm_templates(self):
        """Check the SLURM script templates MACE ships. They find MACE_HOME at
        run time (no install path is written into them), so nothing is
        rewritten; returns the number of templates updated (always 0)."""
        # The job-script templates MACE ships
        slurm_scripts = [
            'mace/submission/submitcrystal23.sh',
            'mace/submission/submit_prop.sh'
        ]

        print("\nChecking SLURM templates...")
        for script_path in slurm_scripts:
            if not (self.repo_root / script_path).exists():
                print(f"  ⚠️  {script_path} not found")
                continue
            print(f"  ✓ {script_path} finds MACE_HOME at run time; nothing to update")

        return 0

    def check_dependencies(self):
        """Check if required Python packages are installed"""
        # seekpath: the HPKOT band k-paths of 3D cells, in CRYSTAL's basis
        required = ['numpy', 'matplotlib', 'ase', 'spglib', 'seekpath', 'yaml', 'pandas']
        missing = []
        
        print("\nChecking Python dependencies...")
        
        for package in required:
            try:
                __import__(package)
                print(f"  ✓ {package}")
            except ImportError:
                missing.append(package)
                print(f"  ✗ {package} (missing)")
        
        if missing:
            print(f"\nMissing packages: {', '.join(missing)}")
            print("Install with: pip install " + " ".join(missing))
            return False
        
        return True
    
    def create_example_commands(self):
        """Create example command script"""
        examples_path = self.repo_root / 'mace_examples.sh'
        
        content = f'''#!/bin/bash
# MACE (Mendoza Automated CRYSTAL Engine) Example Commands
# After sourcing your shell config or activate_mace.sh

echo "MACE (Mendoza Automated CRYSTAL Engine) Example Commands"
echo "=============================="
echo ""
echo "D12 Creation:"
echo "  # Convert CIF files to D12 (run in the directory with the .cif files)"
echo "  mace convert"
echo ""
echo "  # Create D12 from an optimized structure"
echo "  mace opt2d12 material.out"
echo ""
echo "D3 Creation:"
echo "  # Create property calculations"
echo "  mace opt2d3 material.out --calc-type BAND"
echo "  mace opt2d3 material.out --calc-type DOSS"
echo "  mace opt2d3 material.out --calc-type TRANSPORT"
echo ""
echo "Job Management:"
echo "  # Run comprehensive workflow"
echo "  mace workflow --interactive"
echo ""
echo "  # Submit jobs (a file or a directory; defaults to the current directory)"
echo "  mace submit material.d12"
echo "  mace submit ."
echo ""
echo "  # Monitor calculations"
echo "  mace monitor --status"
echo "  mace monitor"
echo ""
echo "Analysis:"
echo "  # Extract properties from completed outputs"
echo "  mace analyze --extract-properties ."
echo ""
echo "Plotting:"
echo "  # Plot band structures, DOS, CIFs, and overviews"
echo "  mace plotting"
echo ""
echo "MACE GUI:"
echo "  # Browse, view and set up calculations in your browser"
echo "  mace gui --dir . --open"
echo ""
echo "Current environment:"
echo "  MACE_HOME=$MACE_HOME"
echo "  All script directories are in PATH"
'''
        
        with open(examples_path, 'w') as f:
            f.write(content)
        
        examples_path.chmod(0o755)
        print(f"\n✓ Created examples script: {examples_path}")
    
    def run_setup(self, args):
        """Run the complete setup process"""
        # Show the themed MACE banner (static -- no animation during setup).
        # Routed through the mace.utils.ui facade; guarded so a pre-install env
        # without rich/mace cleanly falls back to plain text.
        try:
            sys.path.insert(0, str(self.repo_root))
            from mace.utils import ui
            from mace import __version__ as _mace_version
            ui.banner(_mace_version, animate=False)
        except Exception:
            print("MACE (Mendoza Automated CRYSTAL Engine) Setup")
            print("=============================================")
        
        print(f"\nRepository location: {self.repo_root}")
        print(f"Detected shell: {self.shell}")
        shell_file_str = ', '.join(str(f) for f in self.shell_rc) if isinstance(self.shell_rc, list) else str(self.shell_rc)
        print(f"Shell config file: {shell_file_str}")
        
        if not args.no_shell:
            self.repair_pythonpath_line()

        # Check existing setup
        if not args.force and not self.check_existing_setup():
            print("\nSetup already complete. Use --force to reconfigure.")
            return
        
        # Update shell configuration
        if not args.no_shell:
            updated = self.update_shell_config(add_to_path=args.add_to_path)
            if updated:
                if isinstance(self.shell_rc, list):
                    print(f"\n⚠  Run 'source ~/.zshrc' or 'source ~/.bashrc' to apply changes")
                else:
                    print(f"\n⚠  Run 'source {self.shell_rc}' to apply changes")
                print("  or start a new terminal session")
        
        # Create activation script
        self.create_activation_script()
        
        # Update SLURM templates if requested
        if args.update_templates:
            self.update_slurm_templates()
        
        # Check dependencies
        if not args.skip_deps:
            self.check_dependencies()
        
        # Create examples
        self.create_example_commands()
        
        # Final instructions
        print("\n" + "="*50)
        print("Setup Complete!")
        print("="*50)
        print("\nTo start using MACE:")
        print(f"1. Source your shell config: source {self.shell_rc}")
        print("   OR")
        print("   Source the activation script: source activate_mace.sh")
        print("\n2. Verify setup: echo $MACE_HOME")
        print("\n3. See examples: ./mace_examples.sh")
        
        if args.add_to_path:
            print("\n4. You can now run MACE commands from anywhere:")
            print("   mace workflow --interactive       # Interactive workflow planning")
            print("   mace submit file.d12              # Submit calculations")
            print("   mace monitor                      # Monitor progress (live dashboard)")
            print("   mace analyze --extract-properties # Extract properties")
            print("   mace convert                      # Convert CIFs (run in the CIF directory)")
            print("\n   More commands:")
            print("   mace opt2d12 file.out             # D12 creation")
            print("   mace opt2d3 file.out              # D3 creation")
            print("   mace plotting                     # Plot band/DOS/cube/FREQ/IR/Raman")
            print("   mace gui --dir . --open           # MACE GUI in your browser (docs/gui.md)")
            print("   mace monitor --status             # Queue status")

def main():
    parser = argparse.ArgumentParser(
        description='Setup MACE (Mendoza Automated CRYSTAL Engine) environment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic setup
  python setup_mace.py
  
  # Add scripts to PATH
  python setup_mace.py --add-to-path
  
  # Update SLURM templates with current location
  python setup_mace.py --update-templates
  
  # Force reconfiguration
  python setup_mace.py --force
"""
    )
    
    parser.add_argument('--add-to-path', action='store_true',
                        help='Add MACE to your PATH')
    parser.add_argument('--update-templates', action='store_true',
                        help='Update SLURM script templates with current location')
    parser.add_argument('--no-shell', action='store_true',
                        help='Skip shell configuration file updates')
    parser.add_argument('--skip-deps', action='store_true',
                        help='Skip dependency checking')
    parser.add_argument('--force', action='store_true',
                        help='Force reconfiguration even if already set up')
    parser.add_argument('--shell', choices=['bash', 'zsh', 'both'],
                        help='Specify shell to configure (default: auto-detect and ask)')
    
    args = parser.parse_args()
    
    setup = MACESetup(shell=args.shell)
    setup.run_setup(args)

if __name__ == '__main__':
    main()