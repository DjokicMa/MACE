	# (MACE test cluster) wait until the data service accepts connections: it was started without waiting
	# ("pg_ctl -W start") and the status check above sees only its process, so createdb could reach it while it
	# was still starting ("the database system is starting up", or no socket yet)
	waited=0
	until su ${user} -c "/bin/sh -c '${PGSQL_LIBSTR} ${bin_dir}/pg_isready -q -p ${port}'" > /dev/null 2>&1
	do
		if [ ${waited} -ge 120 ]; then
			echo "PBS Data Service did not accept connections on port ${port} within 120 s"
			echo "Error creating PBS datastore"
			${server_ctl} stop > /dev/null 2>&1
			cleanup
			exit 1
		fi
		sleep 1
		waited=$((waited + 1))
	done
