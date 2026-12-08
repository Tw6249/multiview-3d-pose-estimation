# teleopctl (and g1ctl alias) bash Tab completion:
#   eval "$(teleopctl completion)"  or  source scripts/teleopctl_completion.bash
_teleopctl_complete() {
    local cur prev sub
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    sub="${COMP_WORDS[1]:-}"
    local cmds="menu help g1 roban go routes status attach log d key stop free-cams probe stream ctrl home limp preview calib calib-solve v2p bench compare web completion"
    local routes="default r1 r2 r3 gmr_mhe lowlat smooth"
    local g1_routes="${routes} decoupled"
    if [[ ${COMP_CWORD} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "${cmds}" -- "${cur}") )
        return 0
    fi
    case "${prev}" in
        --route)
            if [[ "${sub}" == "ctrl" ]]; then
                COMPREPLY=( $(compgen -W "${g1_routes} auto" -- "${cur}") )
            elif [[ "${sub}" == "g1" ]]; then
                COMPREPLY=( $(compgen -W "${g1_routes}" -- "${cur}") )
            else
                COMPREPLY=( $(compgen -W "${routes} roban" -- "${cur}") )
            fi
            return 0
            ;;
        --target) COMPREPLY=( $(compgen -W "roban2 roban" -- "${cur}") ); return 0 ;;
        --mode)
            if [[ "${sub}" == "home" ]]; then
                COMPREPLY=( $(compgen -W "stance ai" -- "${cur}") )
            else
                COMPREPLY=( $(compgen -W "stand-test arm heft decoupled" -- "${cur}") )
            fi
            return 0
            ;;
        --roban-mode) COMPREPLY=( $(compgen -W "stand-test arm heft decoupled" -- "${cur}") ); return 0 ;;
        --heading-mode) COMPREPLY=( $(compgen -W "auto imu_closed_loop yaw_rate" -- "${cur}") ); return 0 ;;
        --link) COMPREPLY=( $(compgen -W "wired wifi" -- "${cur}") ); return 0 ;;
        --preview-s) COMPREPLY=( $(compgen -W "0.25 0.5 1.0" -- "${cur}") ); return 0 ;;
        --smpl-mode) COMPREPLY=( $(compgen -W "v1 v2_neutral v2_fitted" -- "${cur}") ); return 0 ;;
        --retargeter) COMPREPLY=( $(compgen -W "gmr gmr_mhe" -- "${cur}") ); return 0 ;;
    esac
    case "${sub}" in
        g1) COMPREPLY=( $(compgen -W "${g1_routes} --route --link --preview-s --policy" -- "${cur}") ) ;;
        go) COMPREPLY=( $(compgen -W "${g1_routes} roban --route --link --preview-s --policy" -- "${cur}") ) ;;
        status) COMPREPLY=( $(compgen -W "--detail" -- "${cur}") ) ;;
        stream) COMPREPLY=( $(compgen -W "${routes} roban --route --target --roban-mode --print" -- "${cur}") ) ;;
        roban) COMPREPLY=( $(compgen -W "--mode --target --ctl --auto-activate --detach --print" -- "${cur}") ) ;;
        ctrl) COMPREPLY=( $(compgen -W "--ground --sim --decoupled --track-waist-yaw --heading-mode --route --policy --preview-s --steady --print --detach" -- "${cur}") ) ;;
        home) COMPREPLY=( $(compgen -W "--mode --link --sim --no-release-mode --no-stand-up --stand-action --yes --detach --print" -- "${cur}") ) ;;
        compare) COMPREPLY=( $(compgen -W "--routes --episodes --print" -- "${cur}") ) ;;
        key) COMPREPLY=( $(compgen -W "yes e x s r q d damp" -- "${cur}") ) ;;
        stop) COMPREPLY=( $(compgen -W "stream ctrl probe preview calib calib_solve sim_eval all" -- "${cur}") ) ;;
        attach|log) COMPREPLY=( $(compgen -W "stream ctrl probe preview calib calib_solve sim_eval" -- "${cur}") ) ;;
    esac
}
complete -F _teleopctl_complete teleopctl g1ctl
